"""Local-only API and accessible browser interface for Festival Voice Builder."""

from contextlib import asynccontextmanager
import asyncio
import logging
import os
from pathlib import Path
import re
from secrets import compare_digest, token_urlsafe
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile
from threading import Thread

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .jobs import Jobs
from .media import DATA, ROOT, engine_command, linux_path, store_output_folder
from .nvda_stream import realtime
from .pianissimo import ASR_RUNTIME_VERSION, DEVICE_CHOICES, MODEL_ID, cuda_installed, model_available
from .projects import (DEFAULT_MODEL, MAXIMUM_PROFILE, METHODS, QUALITY, SYNTHESIS_METHODS, Projects, build_variant_keys,
                       check_id, entries, file_label, new_id, prepared_wavs, refresh_nvda, run_engine,
                       variant_args)
from .transcribe import LANGUAGES, read_json, write_json

PAGES = ROOT / "web"
CHUNK = 8 * 1024**2
HTK_ARCHIVE_LIMIT = 32 * 1024**2
HTK_PROJECT = "cambridge-htk"
LEVELS = {"segment", "word", "token", "phone"}
projects = Projects(DATA / "voices")
DELETED_VOICES = DATA / ".deleted-voices"
browser_tabs = 0
last_tab_closed = None


def handle_work(job, check, report):
    if job["action"] == "install-htk":
        archive = DATA / "htk" / job["settings"]["archive"]
        return run_engine("install-htk", linux_path(archive), check=check, report=report)
    return projects.work(job, check, report)


jobs = Jobs(DATA / "jobs", handle_work)
token_file = DATA / "service-token.json"
if not token_file.is_file():
    write_json(token_file, {"token": token_urlsafe(32)})
TOKEN = read_json(token_file)["token"]


def purge_deleted_voice(directory):
    try:
        project = read_json(directory / "project.json")
        check_id(project["id"])
        if project["id"] != directory.name:
            raise ValueError("The staged voice identifier does not match the project folder.")
        prepared = project.get("prepared") or {}
        identifiers = {item["engine_id"] for item in (prepared, *project["variants"].values()) if item.get("engine_id")}
        if identifiers or (directory / "prepared").is_dir():
            realtime.release_voice(project["id"], identifiers)
            run_engine("remove-project", project["id"], *sorted(identifiers))
        for item in directory.iterdir():
            if item.name == "project.json":
                continue
            if item.is_dir() and not item.is_symlink():
                shutil.rmtree(item)
            else:
                item.unlink()
        (directory / "project.json").unlink()
        directory.rmdir()
    except (OSError, RuntimeError, ValueError):
        logging.getLogger(__name__).exception("Cleanup will be retried for deleted voice %s", directory.name)


def purge_deleted_voices():
    for directory in DELETED_VOICES.iterdir():
        if (directory / "project.json").is_file():
            purge_deleted_voice(directory)
        elif directory.is_dir() and not any(directory.iterdir()):
            directory.rmdir()


@asynccontextmanager
async def lifespan(_application):
    for project in projects.list():
        build = next((work for work in jobs.list(project["id"]) if work["action"] == "build"), None)
        if build:
            sync_interrupted_variant(project, build)
    refresh_nvda(projects)
    jobs.start()
    if DELETED_VOICES.is_dir():
        Thread(target=purge_deleted_voices, name="Festival project cleanup", daemon=True).start()
    try:
        yield
    finally:
        realtime.close()
        if os.name == "nt":
            from .guest import close_guest
            close_guest()


def sync_interrupted_variant(project, job):
    if job["state"] not in {"cancelled", "paused"} or project["revision"] != job["settings"].get("revision"):
        return
    variant = project["variants"].get(job.get("variant"))
    if variant and variant["state"] in {"running", "paused", "failed"} and variant["state"] != job["state"]:
        variant["state"] = job["state"]
        variant.pop("detail", None)
        projects.save(project)


app = FastAPI(title="Festival Voice Builder", docs_url=None, redoc_url=None, openapi_url=None,
              lifespan=lifespan)
app.mount("/assets", StaticFiles(directory=PAGES), name="assets")


@app.middleware("http")
async def localhost_only(request, call_next):
    host = request.headers.get("host", "")
    if not re.fullmatch(r"(?:127\.0\.0\.1|localhost)(?::[0-9]{1,5})?", host):
        return JSONResponse({"detail": "Festival Voice Builder listens on this computer only."}, status_code=403)
    site = request.headers.get("sec-fetch-site")
    opening_app = (request.method == "GET" and request.url.path == "/"
                   and request.headers.get("sec-fetch-mode") == "navigate"
                   and request.headers.get("sec-fetch-dest") == "document")
    if site not in {None, "same-origin", "none"} and not opening_app:
        return JSONResponse({"detail": "Open the Festival Voice Builder page directly."}, status_code=403)
    if request.method not in {"GET", "HEAD"}:
        if not compare_digest(request.headers.get("x-fvb-token", ""), TOKEN):
            return JSONResponse({"detail": "The local session token is missing. Refresh the page."}, status_code=403)
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Content-Security-Policy"] = ("default-src 'self'; base-uri 'none'; frame-ancestors 'none'; "
                                                   "form-action 'self'; media-src 'self' blob:")
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.exception_handler(ValueError)
async def value_error(_request, exc):
    return JSONResponse({"detail": str(exc)}, status_code=400)


@app.exception_handler(RuntimeError)
async def runtime_error(_request, exc):
    return JSONResponse({"detail": str(exc)}, status_code=500)


def mutable(id_):
    if jobs.busy(id_):
        raise ValueError("An active job is using this voice. Finish or cancel it first.")


@app.get("/")
def interface():
    return FileResponse(PAGES / "index.html")


@app.get("/api/session")
def session():
    return {"app": "Festival Voice Builder", "token": TOKEN, "methods": SYNTHESIS_METHODS,
            "legacyQualityLabels": {key: label for key, label in QUALITY.items() if key != MAXIMUM_PROFILE},
            "languages": LANGUAGES, "model": MODEL_ID, "asrAvailable": model_available(DEFAULT_MODEL),
            "asrRuntimeVersion": ASR_RUNTIME_VERSION, "cudaAvailable": cuda_installed(DEFAULT_MODEL),
            "free": shutil.disk_usage(DATA).free, "uploadChunk": CHUNK}


@app.post("/api/shutdown")
def shutdown(request: Request):
    shutdown_worker = getattr(request.app.state, "shutdown", None)
    if shutdown_worker:
        request.app.state.stopping = True
        shutdown_worker()
    return {"stopping": bool(shutdown_worker)}


@app.get("/api/browser")
async def browser_connection(request: Request):
    async def connected():
        global browser_tabs, last_tab_closed
        browser_tabs += 1
        if last_tab_closed is not None:
            last_tab_closed.cancel()
            last_tab_closed = None
        try:
            yield "retry: 250\n\n"
            while not getattr(request.app.state, "stopping", False):
                await asyncio.sleep(1)
                yield ": open\n\n"
        finally:
            browser_tabs -= 1
            if browser_tabs == 0:
                # Give a reload time to replace the old connection.
                last_tab_closed = asyncio.get_running_loop().call_later(1, jobs.cancel_active)

    return StreamingResponse(connected(), media_type="text/event-stream")


@app.get("/api/htk")
def htk_status():
    history = jobs.list(HTK_PROJECT)
    completed = next((job["result"] for job in history if job["state"] == "completed"), None)
    return {"job": history[0] if history else None, "installed": completed}


@app.post("/api/htk")
async def upload_htk(request: Request):
    if request.headers.get("x-fvb-htk-license") != "accepted":
        raise ValueError("Confirm that the archive was downloaded under Cambridge's HTK license.")
    if jobs.busy(HTK_PROJECT):
        raise ValueError("An HTK import is already in progress.")
    folder = DATA / "htk"
    folder.mkdir(exist_ok=True)
    total = 0
    with NamedTemporaryFile(mode="wb", prefix="source-", suffix=".tar", dir=folder, delete=False) as archive:
        path = Path(archive.name)
        try:
            async for chunk in request.stream():
                total += len(chunk)
                if total > HTK_ARCHIVE_LIMIT:
                    raise HTTPException(413, "Choose the Cambridge HTK 3.4.1 source archive (up to 32 MiB).")
                archive.write(chunk)
            if not total:
                raise ValueError("Choose the Cambridge HTK Linux/Unix source archive.")
            archive.close()
            return jobs.enqueue(HTK_PROJECT, "install-htk", {"archive": path.name})
        except BaseException:
            archive.close()
            path.unlink(missing_ok=True)
            raise


@app.get("/api/voices")
def list_projects():
    return [{"id": project["id"], "name": project["name"]} for project in projects.list()]


@app.post("/api/voices")
def create_project(body: dict):
    return projects.create(body.get("name"))


@app.get("/api/voices/{id_}")
def read_project(id_: str):
    data = projects.get(id_)
    return {**data, "jobs": jobs.list(id_), "free": shutil.disk_usage(projects.directory(id_)).free}


@app.patch("/api/voices/{id_}")
def change_project(id_: str, body: dict):
    mutable(id_)
    if "language" in body and body["language"] not in ["auto", *LANGUAGES]:
        raise ValueError("Choose a supported language or automatic language identification.")
    if "device" in body and body["device"] not in DEVICE_CHOICES:
        raise ValueError("Choose Auto, CUDA or CPU.")
    if "vad" in body and type(body["vad"]) is not bool:
        raise ValueError("VAD must be enabled or disabled.")
    if body.get("autoExport"):
        item = body["autoExport"]
        value = item.get("folder") if isinstance(item, dict) else None
        folder = Path(value) if isinstance(value, str) else Path()
        if not folder.is_absolute() or not folder.is_dir():
            raise ValueError("Choose an existing folder for automatic transcript export.")
        if set(item.get("levels", [])) - LEVELS:
            raise ValueError("Choose available transcript timestamp levels.")
    result = projects.change(id_, **body)
    refresh_nvda(projects)
    return result


@app.delete("/api/voices/{id_}")
def remove_project(id_: str, body: dict, background_tasks: BackgroundTasks):
    with jobs.lock, projects.lock:
        if jobs.busy(id_, include_exports=True):
            raise ValueError("An active job is using this voice. Finish or cancel it first.")
        project = projects.get(id_)
        if body.get("confirm") != project["name"]:
            raise ValueError("Confirm deletion of the current voice name.")
        DELETED_VOICES.mkdir(exist_ok=True)
        staged = projects.directory(id_).rename(DELETED_VOICES / id_)
        refresh_nvda(projects)
    background_tasks.add_task(purge_deleted_voice, staged)
    return {"state": "deleted"}


@app.post("/api/voices/{id_}/sources")
def source_upload(id_: str, body: dict):
    mutable(id_)
    return projects.add_source(id_, body.get("name", ""), body.get("length"), body.get("fingerprint"))


@app.get("/api/voices/{id_}/sources/{source}/offset")
def upload_position(id_: str, source: str):
    return {"offset": projects.upload_offset(id_, check_id(source))}


@app.put("/api/voices/{id_}/sources/{source}")
async def upload_chunk(id_: str, source: str, offset: int, request: Request):
    mutable(id_)
    upload = bytearray()
    async for piece in request.stream():
        if len(upload) + len(piece) > CHUNK:
            raise HTTPException(413, "An upload chunk may contain at most 8 MiB.")
        upload.extend(piece)
    from starlette.concurrency import run_in_threadpool
    result = await run_in_threadpool(projects.upload, id_, check_id(source), offset, upload)
    return {"offset": result}


@app.post("/api/voices/{id_}/work")
def queue_work(id_: str, body: dict):
    project = projects.get(id_)
    action = body.get("action")
    settings = {"revision": project["revision"]}
    if action == "build":
        variants = build_variant_keys(item.get("method") for item in body.get("variants", []))
        if not variants:
            raise ValueError("Select one or more available training methods.")
        for key in variants:
            if reason := METHODS[key.partition("/")[0]].get("blocked"):
                raise ValueError(reason)
        retrain = set(build_variant_keys(body.get("retrain", [])))
        settings["variants"] = variants
        settings["retrain"] = [key for key in variants if key in retrain]
    elif action in {"export", "units"}:
        folder = Path(body.get("folder") or "")
        if not folder.is_absolute() or not folder.is_dir():
            raise ValueError("Choose an existing output folder.")
        levels = body.get("levels") or []
        if set(levels) - LEVELS:
            raise ValueError("Unknown timestamp levels.")
        kind = body.get("kind", "transcript")
        if kind not in {"transcript", "dataset"}:
            raise ValueError("Unknown export format.")
        settings.update(folder=store_output_folder(folder), kind=kind, levels=levels)
    elif action != "prepare":
        raise ValueError("Unknown job type.")
    with jobs.lock:
        if projects.get(id_)["revision"] != settings["revision"]:
            raise ValueError("The project changed. Start the job again for the current training material.")
        return jobs.enqueue(id_, action, settings)


@app.post("/api/jobs/{id_}/control")
def job_control(id_: str, body: dict):
    with jobs.lock:
        work = jobs.control(check_id(id_), body.get("operation"))
        if work["action"] == "build" and work["state"] in {"cancelled", "paused"} and work.get("variant"):
            with projects.lock:
                sync_interrupted_variant(projects.get(work["project"]), work)
        return work


@app.get("/api/jobs/{id_}/log")
def job_log(id_: str):
    jobs.get(check_id(id_))
    path = DATA / "jobs" / f"{id_}.log"
    if not path.is_file():
        return {"log": "There are no recorded events for this job yet."}
    with path.open("rb") as file:
        file.seek(max(0, path.stat().st_size - 32768))
        return {"log": file.read().decode("utf-8", errors="replace")}


@app.get("/api/voices/{id_}/transcript")
def read_transcript(id_: str, offset: int = 0):
    if offset < 0:
        raise ValueError("Page offset cannot be negative.")
    project = projects.get(id_)
    if not project["prepared"]:
        return {"clips": [], "total": 0, "revision": project["revision"]}
    from itertools import islice
    result = []
    path = Path(project["prepared"]["directory"]) / "clips.jsonl"
    for row in islice(entries(path), offset, offset + 30):
        result.append({field: row.get(field) for field in ("id", "text", "source", "dataset_id", "start_sample", "end_sample")})
    return {"clips": result, "total": project["prepared"]["clips"], "revision": project["revision"]}


@app.patch("/api/voices/{id_}/transcript")
def edit_transcript(id_: str, body: dict):
    edits = body.get("edits", [{"clip": body.get("clip"), "text": body.get("text")}])
    with jobs.lock:
        mutable(id_)
        result = projects.revise_clips(id_, edits, body.get("revision"))
        refresh_nvda(projects)
        return result


@app.get("/api/voices/{id_}/clips/{clip}")
def listen_clip(id_: str, clip: str):
    project = projects.get(id_)
    if not project["prepared"] or not re.fullmatch(r"[a-z0-9-]{1,70}", clip):
        raise HTTPException(404, "No matching prepared clip.")
    path = prepared_wavs(project["prepared"]) / f"{clip}.wav"
    return wav_response(path)


@app.get("/api/voices/{id_}/units")
def recorded_units(id_: str, variant: str, phone: str = "", offset: int = 0):
    from .units import unit_page
    return unit_page(projects.get(id_), variant, phone, max(0, offset))


@app.get("/api/voices/{id_}/units/{number}")
def recorded_unit_audio(id_: str, number: int, variant: str):
    from .units import unit_audio
    return Response(unit_audio(projects.get(id_), variant, number), media_type="audio/wav")


@app.post("/api/voices/{id_}/variants")
def manage_variant(id_: str, body: dict):
    mutable(id_)
    project = projects.get(id_)
    operation = body.get("operation")
    key = body.get("variant")
    if operation == "preset":
        name = projects.name(body.get("name"))
        keys = build_variant_keys(body.get("variants", []))
        if not keys:
            raise ValueError("Choose training methods for the saved combination.")
        project["presets"][name] = keys
    elif operation == "nvda-all":
        for variant in project["variants"].values():
            if variant["state"] == "ready":
                variant["installed"] = bool(body.get("enabled"))
    else:
        if key not in project["variants"]:
            raise ValueError("Unknown trained variant.")
        variant = project["variants"][key]
        if operation in {"nvda", "default"} and variant["state"] != "ready":
            raise ValueError("Select a current trained variant.")
        if operation == "default":
            project["default"] = key
        elif operation == "nvda":
            variant["installed"] = bool(body.get("enabled"))
        elif operation == "confirm-listening":
            if variant["state"] != "review" or body.get("confirm") is not True:
                raise ValueError("Confirm that you heard and understood the current sample.")
            if not Path(variant["proof"]).is_file():
                raise ValueError("The current verification sample is unavailable.")
            variant["state"] = "ready"
            variant["metrics"]["listening_check"] = "confirmed"
        elif operation == "delete":
            if body.get("confirm") is not True:
                raise ValueError("Confirm this change to the variant.")
            run_engine("remove", variant["engine_id"], variant["method"], variant["profile"], *variant_args(variant))
            del project["variants"][key]
            if project["default"] == key:
                project["default"] = None
        elif operation != "default":
            raise ValueError("Unknown variant action.")
    projects.save(project)
    refresh_nvda(projects)
    return project


@app.post("/api/voices/{id_}/speak")
def speak(id_: str, body: dict):
    project = projects.get(id_)
    key = body.get("variant") or project["default"]
    if not key:
        raise ValueError("Select a variant for Type & Talk.")
    path, metrics = projects.speak(project, key, body.get("text"))
    return {"id": path.stem, "metrics": metrics}


def wav_response(path, download=False, label="sample.wav"):
    if not path.is_file():
        raise HTTPException(404, "The audio file is not available.")
    return FileResponse(path, media_type="audio/wav", filename=label if download else None)


@app.get("/api/voices/{id_}/proof")
def proof_audio(id_: str, variant: str):
    profile = projects.ready_variant(projects.get(id_), variant, allow_review=True)
    return wav_response(Path(profile["proof"]))


@app.get("/api/voices/{id_}/samples/{sample}")
def sample_audio(id_: str, sample: str, download: bool = False):
    project = projects.get(id_)
    directory = projects.directory(id_) / "samples"
    check_id(sample)
    info_path = directory / f"{sample}.json"
    if not info_path.exists():
        raise HTTPException(404, "The synthesized sample is not available.")
    saved = read_json(info_path)
    variant = project["variants"].get(saved["variant"])
    if (not variant or variant["state"] not in {"ready", "review"} or variant["engine_id"] != saved["engine_id"] or
            variant.get("generation") != saved.get("generation")):
        raise HTTPException(410, "This sample belongs to an older or removed model. Synthesize the text again.")
    return wav_response(directory / f"{sample}.wav", download, file_label(project["name"]) + " - " +
                        file_label(saved["variant"]) + ".wav")


@app.post("/api/folder")
def browse_folder():
    result = subprocess.run([sys.executable, str(ROOT / "fvoice/folder_picker.py")],
                            capture_output=True, encoding="utf-8", timeout=600,
                            env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    if result.returncode:
        raise RuntimeError("The Windows folder dialog could not open. Enter the absolute path in the folder field.")
    return {"folder": result.stdout.rstrip("\r\n")}


@app.get("/api/nvda/addon")
def addon():
    path = ROOT / "FestivalSpeechSynthesizer.nvda-addon"
    if not path.is_file():
        raise HTTPException(404, "The NVDA add-on package is not in this installation.")
    return FileResponse(path, filename=path.name)


@app.get("/api/nvda/voices")
def registered_voices():
    return read_json(DATA / "nvda-voices.json")


def nvda_variant(identifier):
    if not isinstance(identifier, str) or identifier not in registered_voices():
        raise ValueError("The NVDA voice is no longer enabled.")
    id_, key = identifier.split("/", 1)
    project = projects.get(id_)
    return project, key, projects.ready_variant(project, key)


@app.post("/api/nvda/warm")
def warm_screen_reader(body: dict):
    _, _, variant = nvda_variant(body.get("voice"))
    realtime.warm(variant)
    return {"ready": True}


@app.post("/api/nvda/speak")
def screen_reader_speech(body: dict):
    project, key, variant = nvda_variant(body.get("voice"))
    text = body.get("text", "")
    rate = body.get("rate", 50)
    pitch = body.get("pitch", 50)
    if not isinstance(text, str) or not text.strip() or len(text) > 4000 or "\0" in text:
        raise ValueError("Enter between 1 and 4,000 characters of screen reader text.")
    if type(rate) is not int or not 0 <= rate <= 100:
        raise ValueError("Invalid screen reader speech rate.")
    if type(pitch) is not int or not 0 <= pitch <= 100:
        raise ValueError("Invalid screen reader speech pitch.")
    try:
        return Response(realtime.speak(variant, text, rate, pitch), media_type="audio/wav")
    except (OSError, RuntimeError, ValueError):
        pass
    directory = DATA / "nvda-cache"
    directory.mkdir(exist_ok=True)
    output = directory / (new_id() + ".wav")
    try:
        cold_screen_reader(project, key, text, output, rate, pitch)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
        output.unlink(missing_ok=True)
        raise
    from starlette.background import BackgroundTask
    return FileResponse(output, media_type="audio/wav", background=BackgroundTask(output.unlink, missing_ok=True))


def cold_screen_reader(project, key, text, output, rate, pitch):
    if rate == 50 and pitch == 50:
        projects.speak(project, key, text, output)
    else:
        original = output.with_name(output.stem + "-original.wav")
        try:
            projects.speak(project, key, text, original)
            command = engine_command("/usr/bin/python3", linux_path(ROOT / "engine/realtime.py"), "--adjust",
                                     linux_path(original), linux_path(output), str(rate), str(pitch))
            subprocess.run(command, check=True, capture_output=True,
                           creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        finally:
            original.unlink(missing_ok=True)
