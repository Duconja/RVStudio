# RV Studio 1.3 za ComfyUI

Četiri noda za zamenu lica u videu preko [ReActora](https://github.com/Gourieff/ComfyUI-ReActor). Povezani [workflow](examples/RVStudio.json) koristi Load Video → ReActor FaceSwap → Preview & Save i standardni Load Image. Četvrti node Video Gallery ostaje zaseban kao u 1.2. Nema temporalne stabilizacije ni mešanja susednih frejmova.

## Instalacija iz Git repozitorijuma

Ako već koristiš ZIP verziju, prvo ugasi ComfyUI i premesti prethodni folder RVStudio izvan custom_nodes. Iz glavnog ComfyUI foldera na Windowsu pokreni

```cmd
git clone https://github.com/DusanDuki77/RVStudio.git custom_nodes\RVStudio
venv\Scripts\python.exe -m pip install -r custom_nodes\RVStudio\requirements.txt
```

Za kasnije ažuriranje Git instalacije koristi `git -C custom_nodes\RVStudio pull --ff-only`. Restartuj ComfyUI, pritisni Ctrl+F5 i prevuci examples/RVStudio.json na platno. Sa GitHub ZIP-om preimenuj raspakovani RVStudio-main u RVStudio. Za detalje o modelima i Windows Portable vidi niže.

## Prva proba

1. U Load Video klikni na video u input folderu. Za rad bez kopiranja koristi server foldere. Za druge diskove podesi RV_VIDEO_ROOTS. Dugme Local folder uvozi izabrani snimak u input/RVImports.
2. U standardnom Load Image izaberi referencu. U plejeru prvog noda pauziraj na željenom mestu. Postavi IN i OUT dugmadima ili povlačenjem kraja zelene trake. Time se menjaju start_seconds i duration_seconds u direktno povezanom RVSwap nodu.
3. Klikni Preview Frame ili Preview Clip (1–3 s). Treći node prikazuje rezultat. Klizač Before / After poredi original levo i rezultat desno. Na probnom frejmu izaberi Swapped, Original, Mask, Overlay ili Occlusion. Occlusion prikazuje XSeg prepreke u poravnatom regionu lica. BiSeNet sam nema XSeg podatke.
4. Normalan Run obrađuje ceo zadati isečak i čuva ga u output. Preview šalje izdvojeni zahtev u ComfyUI red, obrađuje samo traženi frejm ili kratki klip i koristi temp. Za preview koristi direktne veze između tri RV noda kao u primeru. Ostali izlazni nodovi na platnu se ne pokreću tim dugmadima.

## Load Video

- Pretraga, sortiranje po nazivu, veličini, datumu i trajanju, reprodukcija prelaskom miša, veličina sličica i trajanje na sličici. Zvezdica pamti server folder u pregledaču. Padajući meni čuva i poslednju lokaciju. Server lista se proverava otprilike na 7,5 sekundi. Promene lokalnog foldera sa diska traže novi izbor.
- Dugmad uz klizač pomeraju za 1 / prosečni FPS. Za VFR izvor to je aproksimacija. Pregled snimka u nepodržanom kodeku može sačekati pravljenje H.264 kopije za pregled u temp.
- Lock face zatim klik na lice postavlja poziciju i trenutak reference iz ciljnog videa. Ako ReActor ne nađe dovoljno slično lice u nekom frejmu, zadržava original. Ovo zahteva recognition model, može biti sporije i nije nepogrešivo. Unlock face vraća najveće lice. Kod promene kadra proveri izbor. Zaključavanje ima prednost nad optičkim praćenjem.
- Ctrl ili Shift + klik na server sličice pravi višestruki izbor. Queue selected šalje odvojene zadatke u ComfyUI. Za više identiteta otvori Batch u RVSwap, učitaj spisak slika iz korena input i označi reference. Koristi standardni Load Image bez FACE_MODEL veze. Queue references radi na aktuelnom videu. Queue selected kombinuje izabrane snimke sa izabranim referencama. Za različite snimke zaključavanje lica se isključuje. Vremenski opseg je zajednički.
- Za nastavak serije ponovi isti izbor. Pregledač na localhost/HTTPS pamti završene zadatke i proverava da li fajl još postoji. Nastavak je na nivou završenog videa. Ako se sadržaj reference promeni pod istim imenom ili je potrebno ponovno renderovanje, koristi Reset completed list. Redom i otkazivanjem upravlja ComfyUI.

## ReActor FaceSwap

- Preseti Draft, Fast, Balanced, Quality i Ultra menjaju podešavanja mimike, maski, rezolucije obrade i detalja. Kreni sa Balanced. Quality koristi četiri prolaza, a Ultra devet prolaza INSwappera i LivePortrait. Pixel Boost 512 koristi 16 prolaza. To je obrada poduzoraka, bez povećanja nativne rezolucije modela. Zahteva INSwapper 128 sa izloženom ONNX sesijom.
- Advanced Quality podešava obnovu, jačinu, usklađivanje boje i prenos fine teksture. Za spoljne modele instaliraj odgovarajuće GFPGAN, CodeFormer ili GPEN BFR 512/1024 ONNX varijante u models/facerestore_models. Očekuju se RGB NCHW ulaz i izlaz od -1 do 1 i opcioni parametar fidelity. Adaptive preskače mala i oštra lica, a ako nema kompatibilnog modela koristi blago lokalno izoštravanje.
- Mask Settings kontroliše očuvanje usta i očiju, opacity, eroziju i feather. Očuvanje usta i očiju zavisi i od jačine ekspresije.
- Performance omogućava lokalni keš detekcija i maski. Ključ uključuje sadržaj frejma ili poravnatog isečka i verziju analize. Baza analysis.sqlite ima limit oko 2 GiB. Sličice i metapodaci čuvaju se zasebno. Lokacija je ComfyUI/user/rvstudio_cache ili RV_CACHE_DIR. Keš može sadržati osetljive sličice i podatke o licima. Za čišćenje zatvori ComfyUI pa ukloni taj folder. Isključivanje keša analize sprečava dalju upotrebu baze, bez brisanja starih podataka.
- Opciono optičko praćenje (isključeno po početnoj postavci) predviđa položaj do četiri sledeća frejma uz proveru greške i ponovnu detekciju. Ne filtrira teksturu ili pokret kroz vreme. Adaptive VRAM je konzervativna procena za ograničavanje broja radnika, bez garancije da je memorija dovoljna. Try NVIDIA decode je opcioni PyAV CUDA režim. Ako početno otvaranje ne uspe vraća se na CPU. Isključi opciju ako drajver prijavi grešku usred videa.

## Preview & Save

- H.264 ili H.265 sa Auto, NVENC ili CPU i kvalitetom 1–40. Manji broj daje viši kvalitet. Server proverava NVENC kratkim testom. Ako nije dostupan koristi CPU. Podešavanja se prosleđuju pri slanju prompta u direktnoj vezi Swap → Save tako da se video enkodira jednom. Koristi jedan Save po Swap nodu. Ako spojiš Load direktno na Save, kopira se izvorni fajl.
- Automatsko ime uključuje prefiks, video, dostupno ime reference i jedinstvenu oznaku. Isključi auto_name za samo prefiks i oznaku. Opcioni JSON uz video sadrži i relativnu putanju snimka i naziv reference. Proveri sadržaj pre deljenja.
- Loop, fullscreen, sinhronizovano poređenje i Output za otvaranje foldera su dostupni u Save nodu. Otvaranje foldera radi na lokalnom ComfyUI serveru sa desktopom. Performance prikazuje FPS, trajanje, prosečno vreme poziva faza i broj pogodaka keša. composite_inclusive obuhvata masku i mimiku. Vremena se preklapaju. encoder_feed meri upis u FFmpeg, a VRAM je zauzeće cele kartice na kraju.

## Instalacija na Windowsu

1. Ugasi ComfyUI. Premesti prethodni RVStudio izvan custom_nodes radi čuvanja kopije. Raspakuj ZIP tako da dobiješ `ComfyUI/custom_nodes/RVStudio/__init__.py` i `RVStudio/web130/studio.js`.
2. Ako je verzija 1.2 radila, zavisnosti su iste. Za novu instalaciju pokreni iz glavnog ComfyUI foldera u CMD-u
   ```cmd
   venv\Scripts\python.exe -m pip install -r custom_nodes\RVStudio\requirements.txt
   ```
   Za Windows Portable možeš koristiti install_portable.bat. Potrebni su PyTorch sa podrškom za weights_only, OpenCV i ONNX Runtime iz ComfyUI i ReActor okruženja. Nemoj instalirati drugi ONNX Runtime preko postojećeg samo zbog ovog ažuriranja.
3. Proveri da ReActor radi na slikama. Neophodni su buffalo_l i `models/insightface/inswapper_128.onnx`. Podržana je ReActor struktura sa scripts/reactor_swapper.py, reactor_core/inswap.py, getAnalysisModel i getFaceSwapModel. REACTOR_PATH i RV_INSWAPPER mogu zadati drugu lokaciju.
4. Pokreni ComfyUI, osveži sa Ctrl+F5 i otvori JSON. Izaberi video i referentnu sliku ili odveži Load Image i poveži ReActor FACE_MODEL. Ako su oba povezana, FACE_MODEL ima prednost. Bez Lock face opcije obrađuje se najveće lice po frejmu. Kod više ljudi izbor osobe može da se promeni. Frejm bez detekcije ostaje neizmenjen.

## Prva proba na RTX 3060 12 GB

Počni sa 3 sekunde, fps 0, parallel_frames 2, Balanced, expression_strength 0.8 i Hybrid. Proveri govor, treptanje i prelazak ruke preko lica. Za poređenje ponovi isti isečak sa LivePortrait. Za procenu brzine sačekaj učitavanje modela i uporedi frame/s u konzoli. Ako nedostaje VRAM, spusti parallel_frames na 1 i po potrebi pokreni ComfyUI sa RV_MASK_CPU=1. Kod LivePortraita se samo jedan frejm odjednom generiše kroz PyTorch, dok ReActor i priprema drugih frejmova mogu raditi paralelno.

| Opcija | Funkcija |
|---|---|
| start_seconds, duration_seconds | Početak i dužina isečka. Dužina 0 ide do kraja. |
| fps | 0 koristi prosečan FPS izvora. Pri povećanju FPS-a frejmovi se ponavljaju. |
| parallel_frames | 1–8 radnih niti, redosled upisa je očuvan. |
| Balanced | MediaPipe Face Landmarker u ONNX formatu traži 478 tačaka na originalu i zameni. Odabrane konture kapaka, obrva i usana lokalno podešavaju geometriju. Ako mreža ne prepozna lice, preskače se geometrijska korekcija. |
| LivePortrait | Originalni frejm daje ekspresiju, zamenjeno lice daje izgled i pozu. Modeli za pokret, izgled, stitching, warping i generisanje rade na poravnatom licu. Koristi CUDA uz FP16 autocast kada je dostupna ili znatno sporiji CPU FP32. |
| Off | Standardna ReActor mimika sa odabranom maskom. |
| expression_strength | 0 isključuje korekciju. Veća vrednost jače prenosi mimiku i čuva više originalne unutrašnjosti usta i detalja očiju. Smanji ako se vrati previše originalnih crta. |
| Hybrid | BiSeNet ograničava delove lica, a XSeg smanjuje zamenu na zaklonjenim mestima. |
| BiSeNet | Samo regionalna maska. Korisno za poređenje i za računare bez XSeg modela. |

Treći izlaz `first_mask` je MASK prvog obrađenog frejma. Poveži ga na **Convert Mask to Image → Preview Image**. Belo daje prednost zameni, crno čuva original. Ako u prvom frejmu nema lica, maska je crna. Za pregled zaklanjanja postavi start_seconds na trenutak prepreke. Maska pokazuje završno mešanje nakon ReActora. Tanki predmeti, profili, pokreti i loše svetlo mogu izazvati greške ili treperenje. Korekcije se računaju po frejmu bez vremenskog filtriranja.

## Modeli i preuzimanje

Pri prvom pokretanju izabranog režima RV Studio automatski preuzima nedostajuće dodatne težine sa GitHuba i Hugging Facea u ComfyUI models. Proverava SHA-256 pre čuvanja. Video i slika se ne šalju tim servisima. Preuzimanje može potrajati pre prve trake napretka. Kod greške dobijaš putanju i URL. Za isključivanje preuzimanja postavi `set RV_OFFLINE=1` pre pokretanja ComfyUI.

- U `models/face_parsing` traži se redom bisenet_resnet_18.onnx, bisenet_resnet18.onnx ili resnet18.onnx. RV_PARSER može biti puna putanja do konkretnog modela. Ako model nedostaje, preuzima se referentni BiSeNet iz FaceFusion paketa (53 MB).
- Podrazumevani raspored je 19 klasa, koža 1, obrve 2 i 3, oči 4 i 5, naočare 6, nos 10, unutrašnjost usta 11, usne 12 i 13. Ako dokumentacija tvog modela izričito navodi nos 2 i naočare 3, pre pokretanja postavi `set RV_LABELS=legacy`. Poznata SHA-256 vrednost referentnog modela uvek bira standard. Sam naziv ne može potvrditi raspored nepoznatog modela.
- Hybrid dodaje `models/face_parsing/xseg_1.onnx` (oko 71 MB). Maskiranje bira CUDAExecutionProvider ako je dostupan, inače CPU. U konzoli se vidi izabrani provider.
- Balanced dodaje `models/rvstudio/mesh.onnx` (oko 5 MB). Nije potrebna posebna MediaPipe Python instalacija.
- LivePortrait dodaje oko 522 MB u `models/liveportrait/base_models` i `models/liveportrait/retargeting_models`. Datoteke su navedene u weights.json. Podržane su navedene originalne PyTorch težine. Drugačije ONNX i safetensors varijante nisu zamenljive.

Ako želiš da unapred preuzmeš sve dodatne modele, iz glavnog foldera standardne ComfyUI instalacije pokreni
```cmd
venv\Scripts\python.exe custom_nodes\RVStudio\assets.py --liveportrait
```
Kod prilagođenog models foldera koristi automatsko preuzimanje unutar noda.

## Video galerije

Prevuci donji desni ugao noda. Plejer i sličice u **Load Video** i **Video Gallery** prilagođavaju se raspoloživom prostoru, uz očuvanje proporcija snimka. Dugme Open gallery otvara veći prikaz. Strelica ↑ ide nivo iznad, ↻ ponovo učitava folder. Video Gallery radi i bez Queue.

Local folder prikazuje snimke iz pregledača. U četvrtom nodu ostaju lokalni. U prvom nodu i samostalnoj galeriji klik šalje samo izabrani snimak tvom ComfyUI serveru u input/RVImports. Sačekaj Ready. Za snimke koji su već na serveru koristi izbor foldera iz menija. Podrazumevani server folderi su input i output. Dodatne lokacije na Windowsu možeš zadati pre pokretanja ComfyUI sa `set "RV_VIDEO_ROOTS=D:\Klipovi;E:\Video"`. One su dostupne korisnicima tog servera. Za kodeke koje pregledač ne podržava koristi server folder i FFmpeg pregled.

Preview & Save čuva MP4 i prvu audio traku kao AAC ako postoji. Svako izvršavanje ovog noda čuva novo ime sa prefiksom. Ako se vide samo tekstualna polja, proveri /extensions za studio.js i otvori /rvstudio/gallery na svom ComfyUI serveru.

## Izvori i provera

LivePortrait moduli u lp/ potiču iz [KwaiVGI/LivePortrait](https://github.com/KwaiVGI/LivePortrait/tree/main/src/modules), MIT licenca u lp/LICENSE. [Težine](https://huggingface.co/KlingTeam/LivePortrait), [MediaPipe ONNX](https://huggingface.co/senty-au/face_landmarks_detector-ONNX), [BiSeNet i XSeg](https://github.com/facefusion/facefusion-assets/releases/tag/models-3.1.0) imaju sopstvene uslove korišćenja. Težine se preuzimaju odvojeno.

Provereni su stvarni modeli za ekspresiju i masku na CPU-u. Test video toka je koristio simuliranu ReActor zamenu. Testovi galerija su koristili ComfyUI frontend 1.61.20 sa simuliranim ostatkom servera. CUDA na RTX 3060 i kompletna Windows instalacija nisu testirane ovde.


## Provere i ograničenja

Pokreni `python tests/smoke.py` iz foldera RVStudio u ComfyUI okruženju. Test koristi generisani video i proverava registraciju, workflow, izdvajanje frejma, klip, zvuk, izvoz, pregledačke fajlove, keš i sastavljanje poduzoraka. Ne preuzima težine i ne pokreće ReActor. Fajlovi pod lp/ sadrže licencu originalnih LivePortrait modula. Koristi snimke i identitete za koje imaš dozvolu.
