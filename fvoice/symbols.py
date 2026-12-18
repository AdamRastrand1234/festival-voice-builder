"""Spoken forms of symbols in the transcription languages."""


def _translations(keys, rows):
    return {language: dict(zip(keys.split(), forms.split("|"), strict=True))
            for language, forms in rows.items()}


MATH = _translations("decimal % ‰ + − × ÷ = < > ≠ ≤ ≥ ±", {
    "bg": "запетая|процента|промила|плюс|минус|по|делено на|равно на|по-малко от|по-голямо от|различно от|по-малко или равно на|по-голямо или равно на|плюс минус",
    "hr": "zarez|posto|promila|plus|minus|puta|podijeljeno s|jednako|manje od|veće od|nije jednako|manje ili jednako|veće ili jednako|plus minus",
    "cs": "čárka|procent|promile|plus|minus|krát|děleno|rovná se|menší než|větší než|nerovná se|menší nebo rovno|větší nebo rovno|plus minus",
    "da": "komma|procent|promille|plus|minus|gange|divideret med|er lig med|mindre end|større end|er ikke lig med|mindre end eller lig med|større end eller lig med|plus minus",
    "nl": "komma|procent|promille|plus|min|keer|gedeeld door|is gelijk aan|kleiner dan|groter dan|is niet gelijk aan|kleiner dan of gelijk aan|groter dan of gelijk aan|plus of min",
    "en": "point|percent|per mille|plus|minus|times|divided by|equals|less than|greater than|does not equal|less than or equal to|greater than or equal to|plus or minus",
    "et": "koma|protsenti|promilli|pluss|miinus|korda|jagatud|võrdub|väiksem kui|suurem kui|ei võrdu|väiksem või võrdne|suurem või võrdne|pluss miinus",
    "fi": "pilkku|prosenttia|promillea|plus|miinus|kertaa|jaettuna|on yhtä suuri kuin|pienempi kuin|suurempi kuin|on eri suuri kuin|pienempi tai yhtä suuri kuin|suurempi tai yhtä suuri kuin|plus miinus",
    "fr": "virgule|pour cent|pour mille|plus|moins|fois|divisé par|égale|inférieur à|supérieur à|différent de|inférieur ou égal à|supérieur ou égal à|plus ou moins",
    "de": "Komma|Prozent|Promille|plus|minus|mal|geteilt durch|gleich|kleiner als|größer als|ungleich|kleiner oder gleich|größer oder gleich|plus minus",
    "el": "κόμμα|τοις εκατό|τοις χιλίοις|συν|μείον|επί|διά|ίσον|μικρότερο από|μεγαλύτερο από|διάφορο από|μικρότερο ή ίσο με|μεγαλύτερο ή ίσο με|συν πλην",
    "hu": "vessző|százalék|ezrelék|plusz|mínusz|szor|osztva|egyenlő|kisebb mint|nagyobb mint|nem egyenlő|kisebb vagy egyenlő|nagyobb vagy egyenlő|plusz mínusz",
    "it": "virgola|per cento|per mille|più|meno|per|diviso|uguale a|minore di|maggiore di|diverso da|minore o uguale a|maggiore o uguale a|più o meno",
    "lv": "komats|procenti|promiles|plus|mīnus|reiz|dalīts ar|vienāds ar|mazāks par|lielāks par|nav vienāds ar|mazāks vai vienāds ar|lielāks vai vienāds ar|plus mīnus",
    "lt": "kablelis|procentai|promilės|plius|minus|kart|padalinta iš|lygu|mažiau už|daugiau už|nelygu|mažiau arba lygu|daugiau arba lygu|plius minus",
    "mt": "punt|fil-mija|fil-elf|plus|nieqes|darbiet|diviż bi|huwa daqs|inqas minn|ikbar minn|mhux daqs|inqas minn jew daqs|ikbar minn jew daqs|plus jew minus",
    "pl": "przecinek|procent|promili|plus|minus|razy|podzielić przez|równa się|mniejsze niż|większe niż|nie równa się|mniejsze lub równe|większe lub równe|plus minus",
    "pt": "vírgula|por cento|por mil|mais|menos|vezes|dividido por|é igual a|menor que|maior que|é diferente de|menor ou igual a|maior ou igual a|mais ou menos",
    "ro": "virgulă|la sută|la mie|plus|minus|ori|împărțit la|egal cu|mai mic decât|mai mare decât|diferit de|mai mic sau egal cu|mai mare sau egal cu|plus minus",
    "sk": "čiarka|percent|promile|plus|mínus|krát|delené|rovná sa|menšie ako|väčšie ako|nerovná sa|menšie alebo rovné|väčšie alebo rovné|plus mínus",
    "sl": "vejica|odstotkov|promilov|plus|minus|krat|deljeno z|je enako|manj kot|več kot|ni enako|manj ali enako|več ali enako|plus minus",
    "es": "coma|por ciento|por mil|más|menos|por|dividido entre|igual a|menor que|mayor que|distinto de|menor o igual que|mayor o igual que|más menos",
    "sv": "komma|procent|promille|plus|minus|gånger|delat med|lika med|mindre än|större än|inte lika med|mindre än eller lika med|större än eller lika med|plus minus",
    "ru": "запятая|процентов|промилле|плюс|минус|умножить на|разделить на|равно|меньше|больше|не равно|меньше или равно|больше или равно|плюс минус",
    "uk": "кома|відсотків|проміле|плюс|мінус|помножити на|поділити на|дорівнює|менше|більше|не дорівнює|менше або дорівнює|більше або дорівнює|плюс мінус",
})


SYMBOLS = _translations(". , ? ! : ; / - & @ # ° € $ £", {
    "bg": "точка|запетая|въпросителен знак|удивителен знак|двоеточие|точка и запетая|наклонена черта|тире|и|кльомба|диез|градуса|евро|долара|лири",
    "hr": "točka|zarez|upitnik|uskličnik|dvotočka|točka sa zarezom|kosa crta|spojnica|i|et|ljestve|stupnjeva|eura|dolara|funti",
    "cs": "tečka|čárka|otazník|vykřičník|dvojtečka|středník|lomítko|spojovník|a|zavináč|křížek|stupňů|eur|dolarů|liber",
    "da": "punktum|komma|spørgsmålstegn|udråbstegn|kolon|semikolon|skråstreg|bindestreg|og|snabel-a|firkant|grader|euro|dollars|pund",
    "nl": "punt|komma|vraagteken|uitroepteken|dubbele punt|puntkomma|schuine streep|koppelteken|en|apenstaartje|hekje|graden|euro|dollar|pond",
    "en": "period|comma|question mark|exclamation mark|colon|semicolon|slash|hyphen|and|at|hash|degrees|euros|dollars|pounds",
    "et": "punkt|koma|küsimärk|hüüumärk|koolon|semikoolon|kaldkriips|sidekriips|ja|ätt|trellid|kraadi|eurot|dollarit|naela",
    "fi": "piste|pilkku|kysymysmerkki|huutomerkki|kaksoispiste|puolipiste|kauttaviiva|yhdysmerkki|ja|ät|ristikkomerkki|astetta|euroa|dollaria|puntaa",
    "fr": "point|virgule|point d’interrogation|point d’exclamation|deux-points|point-virgule|barre oblique|trait d’union|et|arobase|dièse|degrés|euros|dollars|livres",
    "de": "Punkt|Komma|Fragezeichen|Ausrufezeichen|Doppelpunkt|Semikolon|Schrägstrich|Bindestrich|und|at|Raute|Grad|Euro|Dollar|Pfund",
    "el": "τελεία|κόμμα|ερωτηματικό|θαυμαστικό|άνω και κάτω τελεία|ερωτηματικό|κάθετος|ενωτικό|και|παπάκι|δίεση|μοίρες|ευρώ|δολάρια|λίρες",
    "hu": "pont|vessző|kérdőjel|felkiáltójel|kettőspont|pontosvessző|perjel|kötőjel|és|kukac|kettőskereszt|fok|euró|dollár|font",
    "it": "punto|virgola|punto interrogativo|punto esclamativo|due punti|punto e virgola|barra|trattino|e|chiocciola|cancelletto|gradi|euro|dollari|sterline",
    "lv": "punkts|komats|jautājuma zīme|izsaukuma zīme|kols|semikols|slīpsvītra|defise|un|et|restīte|grādi|eiro|dolāri|mārciņas",
    "lt": "taškas|kablelis|klaustukas|šauktukas|dvitaškis|kabliataškis|pasvirasis brūkšnys|brūkšnelis|ir|eta|grotelės|laipsniai|eurai|doleriai|svarai",
    "mt": "punt|virgola|marka tal-mistoqsija|marka tal-esklamazzjoni|żewġ punti|punt u virgola|linja djagonali|sing|u|at|ħax|gradi|ewro|dollari|liri",
    "pl": "kropka|przecinek|znak zapytania|wykrzyknik|dwukropek|średnik|ukośnik|łącznik|i|małpa|kratka|stopni|euro|dolarów|funtów",
    "pt": "ponto|vírgula|ponto de interrogação|ponto de exclamação|dois pontos|ponto e vírgula|barra|hífen|e|arroba|cardinal|graus|euros|dólares|libras",
    "ro": "punct|virgulă|semnul întrebării|semnul exclamării|două puncte|punct și virgulă|bară oblică|cratimă|și|arond|diez|grade|euro|dolari|lire",
    "sk": "bodka|čiarka|otáznik|výkričník|dvojbodka|bodkočiarka|lomka|spojovník|a|zavináč|mriežka|stupňov|eur|dolárov|libier",
    "sl": "pika|vejica|vprašaj|klicaj|dvopičje|podpičje|poševnica|vezaj|in|afna|lojtra|stopinj|evrov|dolarjev|funtov",
    "es": "punto|coma|signo de interrogación|signo de exclamación|dos puntos|punto y coma|barra|guion|y|arroba|almohadilla|grados|euros|dólares|libras",
    "sv": "punkt|komma|frågetecken|utropstecken|kolon|semikolon|snedstreck|bindestreck|och|snabel-a|fyrkant|grader|euro|dollar|pund",
    "ru": "точка|запятая|вопросительный знак|восклицательный знак|двоеточие|точка с запятой|косая черта|дефис|и|собака|решётка|градусов|евро|долларов|фунтов",
    "uk": "крапка|кома|знак питання|знак оклику|двокрапка|крапка з комою|скісна риска|дефіс|і|равлик|решітка|градусів|євро|доларів|фунтів",
})


SINGULAR = _translations("% ‰ ° € $ £", {
    "bg": "процент|промил|градус|евро|долар|лира",
    "hr": "posto|promil|stupanj|euro|dolar|funta",
    "cs": "procento|promile|stupeň|euro|dolar|libra",
    "da": "procent|promille|grad|euro|dollar|pund",
    "nl": "procent|promille|graad|euro|dollar|pond",
    "en": "percent|per mille|degree|euro|dollar|pound",
    "et": "protsent|promill|kraad|euro|dollar|nael",
    "fi": "prosentti|promille|aste|euro|dollari|punta",
    "fr": "pour cent|pour mille|degré|euro|dollar|livre",
    "el": "τοις εκατό|τοις χιλίοις|μοίρα|ευρώ|δολάριο|λίρα",
    "it": "per cento|per mille|grado|euro|dollaro|sterlina",
    "lv": "procents|promile|grāds|eiro|dolārs|mārciņa",
    "lt": "procentas|promilė|laipsnis|euras|doleris|svaras",
    "mt": "fil-mija|fil-elf|grad|ewro|dollaru|lira",
    "pl": "procent|promil|stopień|euro|dolar|funt",
    "pt": "por cento|por mil|grau|euro|dólar|libra",
    "ro": "la sută|la mie|grad|euro|dolar|liră",
    "sk": "percento|promile|stupeň|euro|dolár|libra",
    "sl": "odstotek|promil|stopinja|evro|dolar|funt",
    "es": "por ciento|por mil|grado|euro|dólar|libra",
    "sv": "procent|promille|grad|euro|dollar|pund",
    "ru": "процент|промилле|градус|евро|доллар|фунт",
    "uk": "відсоток|проміле|градус|євро|долар|фунт",
})
