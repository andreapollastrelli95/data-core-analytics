# Data Core Analytics

Istruzioni per l’assistente di programmazione. Rispondi sempre in italiano. Prima di modificare: fai una copia della cartella.
Dopo ogni modifica: prova che l’app si apra e funzioni da PC e da iPhone (versione web). Mai chiavi, password o dati personali nei commit.
Tutto deve restare gratuito: nessuna soluzione che richieda una carta o un piano a pagamento. Non cancellare file o servizi senza chiedere: spostali in `_da_eliminare/`.

## 1. A cosa serve
Pulizia dati, statistica, machine learning e report su dataset.
Programma desktop Python; la pagina web è una demo.

## 2. Struttura
- main.py, gui/ – programma
- ai_config.py – modelli
- demo/ – demo web
- ramo gh-pages – sito

## 3. Avvio e pubblicazione
```
pip install -r requirements.txt
python main.py
Test: python -m pytest
Pubblicare la demo: push sul ramo gh-pages
```

## 4. Dati e backup
I file restano sul PC (%USERPROFILE% / DCA_HOME).

## 5. Variabili d’ambiente e chiavi (solo i nomi)
- DCA_HOME, PGPASSWORD (facoltative)
- chiave Gemini inserita nel programma

## 6. Cosa NON va toccato
- Niente dataset veri nel repository

## 7. Problemi più probabili
1. **Quota Gemini esaurita (errore 429)** – Si ricarica da sola ogni giorno (verso le 9 italiane). Controlla su aistudio.google.com/usage. Non attivare la fatturazione. La stessa chiave è usata da più app: conviene una chiave diversa per progetto.
2. **Deploy o avvio fallito** – Non si installa: chiudi il programma e rilancia l’installazione; Smart App Control blocca gli .exe non firmati (non disattivarlo).
3. **PC e iPhone non si sincronizzano** – Questa app non sincronizza: i dati stanno solo sul PC.
4. **Servizio gratuito in sospensione** – Nessun servizio online coinvolto.
5. **Chiave scaduta, revocata o non valida** – Crea una nuova chiave su aistudio.google.com/apikey, mettila dove indicato nella sezione 5, riprova, poi elimina la vecchia.

## 8. Aggiornare il modello Gemini
Dove sono scritti i modelli:
- ai_config.py

Come aggiornare:
1. Pagina ufficiale delle dismissioni: https://ai.google.dev/gemini-api/docs/deprecations
2. Pagina dei modelli gratuiti: https://ai.google.dev/gemini-api/docs/pricing (colonna Free Tier)
3. Elenco dei modelli disponibili per la tua chiave (PowerShell):
   (Invoke-RestMethod "https://generativelanguage.googleapis.com/v1beta/models?pageSize=200" -Headers @{"x-goog-api-key"=$env:GEMINI_API_KEY}).models.name
4. Preferisci gli alias gemini-flash-latest e gemini-flash-lite-latest come riserva: seguono da soli le novità.
5. Voce (a dicembre 2026): gemini-3.8-flash-lite-tts e gemini-3.8-flash-tts; con due voci ogni battuta va in una "part" con speechMetadata.speaker.
6. Dopo la modifica: avvia i test, prova l’app, pubblica.
