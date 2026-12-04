# Festival Voice Builder

För några år sedan drömde jag om att bygga min egen talsyntes. Verktygen jag hittade krävde att jag skrev kod eller spelade in långa listor med särskilda meningar. Jag ville kunna börja med en vanlig ljudinspelning och göra resten i ett webbgränssnitt.

Det är idén bakom Festival Voice Builder. Du laddar upp en ljudfil, väljer **Build Voice** och tränar en eller flera varianter av rösten i inspelningen. Sedan skriver du en ny text i **Type & Talk** och lyssnar på hur varianterna låter.

## Kom igång i Windows

1. Välj **Code → Download ZIP** här på GitHub och packa upp hela ZIP-filen i en egen mapp på en lokal disk.
2. Kör **`install.bat`**. Första installationen behöver internet och hämtar allt som behövs till mappen, inklusive Festival, NVIDIA Parakeet och den separata portabla NVDA-kopian. Om en hämtning avbryts kan du köra `install.bat` igen för att fortsätta.
3. När installationen är klar kör du **`run.bat`**. Programmet öppnas i din vanliga webbläsare. Vid en ofullständig installation visar startfilen ett fel direkt och hänvisar till `install.bat`.
4. Välj **New Voice**, ladda upp en inspelning och tryck på **Build Voice**. När bygget är klart kan du jämföra varianterna i **Type & Talk** och ladda ner ljudet som WAV.

Programmet är avsett för Windows 11 och Windows 10 från version 2004, x64. Installationen har provkörts på Windows 11. Räkna med minst 15 GB ledigt för installationen och mer för större röstprojekt.

## Röstvarianter och NVDA

Samma röstprojekt kan byggas med CLUNITS, Multisyn, Hybrid Unit Selection, Standard ClusterGen, Random Forest ClusterGen och HMM/HTS. Du kan välja mellan flera kvalitetsprofiler. Resultatet beror på inspelningen och metoden, så prova gärna samma text med olika varianter.

I **Voice Settings → Manage Variants** kan du aktivera färdiga varianter för **Festival Speech Synthesizer** i NVDA. Där väljer du röstprojekt under **Voice** och metod och kvalitetsprofil under **Variant**. **Delete Voice** i webbgränssnittet raderar projektet och dess varianter. Den [svenska användarguiden](STARTA-HAR.txt) visar hur du installerar tillägget från den portabla NVDA-kopian.

## Portabel installation

Taligenkänning, träning och uppläsning körs lokalt efter installationen. Beroenden, modeller och röstprojekt ligger i programmappen. Stäng den portabla NVDA-kopian och kör `stop.bat` innan du flyttar eller tar bort mappen.
