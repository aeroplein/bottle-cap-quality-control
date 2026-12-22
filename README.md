# Şişe kapağı kalite kontrol prototipi

Bu proje, şişe kapağı görüntülerini inceleyen ve Arduino bağlantısıyla iki servolu rampaya kabul veya ret komutu gönderebilen bir kalite kontrol prototipidir. Dosya analizinde SuperSimpleNet anomali haritası üretir ve kusurlu görüntüler için AK, HS veya ZW tür tahmini sunar. Rampa istasyonunda ResNet18, Combined OR ve SuperSimpleNet seçilebilir.

## Rampa istasyonu

Windows'ta [Operatoru-Baslat.cmd](Operatoru-Baslat.cmd) dosyası İngilizce operatör panelini yerel tarayıcıda açar. Panelden kamera indeksini, COM portunu, modeli ve sağlam kapak komutunu seçin. Seri ve kamera desteği için proje Python ortamında `pyserial` ve `opencv-python` kurulu olmalıdır.

- **Experiment** modunda fiziksel kapak kimliğini ve gerçek etiketi kaydedin. Geçişi hazırlayın ve Arduino tetikledikten sonra gözlediğiniz çıkışı panelde işaretleyin.
- **Automatic** modu tetikle gelen kareyi ve model kararını kaydeder. **Experiment report**, kayıtlı oturumların geçişlerini ve ilk geçiş/tüm deneme özetlerini CSV olarak verir.
- **Data collection**, **File analysis**, **Model evaluation** ve **Speed measurement** görünümlerine aynı panelden erişilir.
- İstasyonun süre aşımı, komut eşlemesi, model dosyaları ve fiziksel deney adımları [rampa kılavuzunda](RAMPA_KULLANIM.md) anlatılır.

Masaüstü başlatıcıyı yerel Windows ortamında `powershell -ExecutionPolicy Bypass -File desktop/build.ps1` ile derleyebilirsiniz. Başlatıcı mevcut haliyle `C:\Projeler\interdisciplinary` yolundaki Python ortamını, proje kaynaklarını ve yerel model paketini kullanır.

60 pilot fotoğraftaki kayıtlı referans kararlarla ResNet18 ve Combined OR kararları 60/60 eşleşti. Bu tekrar çalıştırmada merkezleme filtresi atlandı. Fiziksel çıkış başarısı için etiketli kapak geçişleri ve gözlenen bölmeler ayrıca kaydedilir.

### ONNX dışa aktarımı

Proje Python ortamında `onnx` ve `onnxruntime` kuruluysa, `& '.venv_gpu/Scripts/python.exe' export_station_onnx.py` mevcut ağırlıklardan iki ONNX dosyası oluşturur ve aynı 60 pilot fotoğrafta PyTorch ile ONNX Runtime kararlarını karşılaştırır. Modeller ve karşılaştırma sonuçları `outputs/station_onnx/` içine yazılır.

`resnet18_classifier.onnx`, istasyonun hazırladığı normalize edilmiş `1×3×224×224` float32 kapak kırpımını alır ve kusur olasılığını verir. `supersimplenet_surface.onnx`, normalize edilmiş `1×3×256×256` float32 tam kareden ısı haritası üretir. Kırpma, yüzey bölgesi skoru ve karar eşikleri, karşılaştırma sırasında istasyonun mevcut Python akışında uygulanır.

### Aralık deneyleri

- Gruplanmış sınıflandırma ve lokalizasyon betikleri [experiments](experiments/) altında bulunur. Gruplar benzer ve ardışık karelerden oluşturulduğu için sonuçlar keşif amaçlıdır. Fiziksel kapak kimlikleri ve bağımsız çekim oturumlarıyla doğrulama gereklidir.
- [Weekly_940 senaryosu](datasets/Weekly_940/Scope.txt) 930 farklı fotoğrafa dayanan 940 simülasyon kaydı içerir. Beş haftalık dağılım, 617 sağlam ve 323 kusurlu referans kaydıyla tekrar üretilebilir. Model kararları fiziksel ayırma ölçümü olarak kullanılmaz.

## Veri ve modeller (görüntü ve ağırlık paylaşılmaz)

Bu depoda veri seti görüntüsü ve eğitilmiş model ağırlığı yoktur. Sonuçları yeniden üretmek isteyen, veriyi kaynağından alıp modelleri aşağıdaki ayarlarla kendisi eğitir. Bu yüzden istasyon ve teslim klasörü depodan klonlanınca hazır çalışmaz.

### Veri

- **Real-IAD** ([proje sayfası](https://realiad4ad.github.io/Real-IAD/), [veri kartı](https://huggingface.co/datasets/Real-IAD/Real-IAD); Wang ve ark., CVPR 2024), lisans CC BY-NC-SA 4.0, araştırma amaçlı. Erişim için veri kartındaki koşulları kabul etmek gerekir.
- Yalnız `bottle_cap` kategorisinin **C1 (üstten) görünümü** kullanıldı: 492 sağlam, 511 NG klasörü görüntüsü. NG klasöründe maskesi olmayan 247 görüntü dışarıda bırakıldı; kalan 264 maskeli kusurlu görüntü (65 çukur, 125 çizik, 73 kirlenme, 1 eksik parça).
- İkili ayrım (seed 42, fiziksel kapak klasörüne göre): 355 sağlam eğitim, 39 sağlam doğrulama, 98 sağlam + 264 kusurlu test. Resmî Real-IAD ayrımı değildir.
- Tür ayrımı: 157 eğitim, 53 doğrulama, 53 test (AK/HS/ZW).
- **Yerel görüntüler:** ekibin rampada çektiği kapak fotoğrafları (paylaşılmaz).

### Modeller ve ayarlar

| Model | Veri | Ayarlar |
| --- | --- | --- |
| SuperSimpleNet anomali dedektörü ([resmî kod](https://github.com/blaz-r/SuperSimpleNet), commit `98ab4d5`), ImageNet `wide_resnet50_2` özellik çıkarıcı | Real-IAD C1 sağlam | 256×256, batch 2, 30 epoch, seed 42; öğrenme oranları adaptör 1e-4, kafalar 2e-4; 5. epoch'tan itibaren 0,4 ile çarpılır; eşik = sağlam doğrulama skorlarının %99 kantili (0,10847) |
| Rampaya uyarlama (yukarıdakinin devamı) | 69 sağlam rampa fotoğrafı | 10 epoch, öğrenme oranları 0,1 ile çarpıldı, doğrulamayla epoch seçimi; elips kapak yüzeyi içinde skor, eşik 1,223 |
| SuperSimpleNet tür sınıflandırıcı | Real-IAD maskeli kusurlar | 256×256, batch 2, en çok 30 epoch, patience 8, seed 42, gerçek maske + sınıf ağırlıklı çapraz entropi, sentetik anomali yok, yatay/dikey çevirme; en iyi epoch 16 |
| Doğrusal tür sınıflandırıcı (önceki) | Real-IAD maskeli kusurlar | `wide_resnet50_2` özellikleri, StandardScaler + LogisticRegression(C=0.1, balanced, max_iter=2000) |
| İstasyon ResNet18 | yerel kapak kırpıntıları (106) | ImageNet ResNet18 özellikleri, StandardScaler + LogisticRegression(C=1, balanced, max_iter=2000) |
| Gruplu karşılaştırma: ResNet18, EfficientNet-B0, MobileNetV3-Small | yerel, 29 çekim grubu | ImageNet ön eğitim, AdamW (gövde 1e-4, kafa 1e-3), BCE `pos_weight`, 8 epoch, seed 42/43/44, doğrulama AUROC ile seçim, Youden J eşiği |
| Piksel kafası (kusur yeri) | 66 yerel fotoğraf, 221 maske | donuk ResNet18 layer1–3, 1×1 konvolüsyon kafası, AdamW 3e-3, `pos_weight` 40, 12 epoch, 384 ve 640 genişlik |

## Dosya analizi ve önceki canlı denetim akışı

### Başlangıç

`config.json` içindeki veri ve model yollarını kendi ortamınıza göre düzenleyin. `outputs/` ve model ağırlıkları Git'te takip edilmediğinden, eğitimli ağırlıkların ayrıca sağlanması veya modelin eğitilmesi gerekir. Boş bir `official-SuperSimpleNet/` dizini için proje kökünden aşağıdaki adımları uygulayın. Bağımlılık listesi `official-SuperSimpleNet/requirements.txt` dosyasındadır.

```powershell
git clone https://github.com/blaz-r/SuperSimpleNet.git official-SuperSimpleNet
git -C official-SuperSimpleNet checkout 98ab4d5fbdcdef528fafbc42e4b5ee15f08f5a7d
git -C official-SuperSimpleNet apply ../supersimplenet-compat.patch
```

Windows'ta, yapılandırılmış Python ortamınızdan arayüzü başlatın:

```powershell
& '.venv_gpu\Scripts\python.exe' -X utf8 panel_server.py run app.py --server.address 127.0.0.1
```

**Upload file** görünümünde bir JPG veya PNG seçip **Analyze image** düğmesine basın. Model ilk denetimde arka planda yüklenir. Panel önce ikili kararı, ardından ısı haritasını ve kusurlu görüntülerde tür tahminini gösterir.

### Önceki Arduino canlı denetim akışı

İki servolu Arduino kodunu karta yükleyin ve Arduino IDE'deki Seri Monitör'ü kapatın. Aşağıdaki örnekte `COM4` Arduino portu, `0` kamera indeksidir. Python sağlam kapak için `1`, kusurlu kapak için `0` gönderir. Arduino `1` geldiğinde yön seçiciyi 60° konumuna getirip sağ yolu, `0` geldiğinde 126° konumuna getirip sol yolu kapatır. Fiziksel kutu yönleri tersse komuta `--ok-command 0` ekleyerek gönderilen iki baytın eşlemesini ters çevirebilirsiniz.

```powershell
& '.venv_gpu\Scripts\python.exe' -m pip install pyserial opencv-python
& '.venv_gpu\Scripts\python.exe' live_inspection.py --port COM4 --camera 0
```

Canlı komut modeli açılışta arka planda yükler ve 115200 baud hızında `TETIK` mesajını bekler. İlk kapağı ekranda **Model hazır** göründüğünde bırakın. Tetik gelince Python kameradan kare alır, panelle aynı model ve eşikle karar verir ve Arduino'ya tek bayt gönderir. Bir tetik model hazır olmadan gelirse o denetim modelin yüklenmesini bekler.

Kamerayı kapağı üstten görecek ve bariyerdeki kapak kadrajın ortasında kalacak şekilde konumlandırın. Python, kusur modelini çalıştırmadan önce ortada kapağa benzeyen dairesel bir kenar arar. Kenarı bulamazsa Arduino'ya karar göndermez ve aynı tetik için yeniden kare alır.

İkinci bir PowerShell penceresinde proje klasörüne geçip `app.py` dosyasını yukarıdaki Streamlit komutuyla başlatın. **Operatör paneli → Canlı kamera** bölümünde tetikten önce kamera önizlemesini görebilirsiniz. Kamera önizlemesi bellekten aynı bilgisayardaki tarayıcıya `127.0.0.1:8765` üzerinden sürekli aktarılır. Son sensör tetiği, denetim karesi ve karar tek `outputs/live_status.json` dosyasında güncellenir. Kapak ararken yalnızca ilk reddedilen kare gösterilir. Sonraki denemeler bellekte yapılır.

**Kamerayı kapat** düğmesi kamerayı serbest bırakır ve yeni kare alımını durdurur. Kamera kapalıyken sensör tetiklerse kapak bariyerde bekler. **Kamerayı aç** düğmesi aynı kamera üzerinden denetimi sürdürür. Kare alındıktan sonra başlamış bir model analizi tamamlanır.

Arduino USB ile bağlı değilken kamera önizlemesi çalışır. Canlı denetim seçilen COM portunu yaklaşık saniyede bir tekrar dener. Arduino aynı porta takıldığında sensör dinlemesi başlar.

Yeni bir tetik geldiğinde son tamamlanan karar ve süreleri ekranda kalır. Güncel denetim durumu sensör kartında ayrı gösterilir. Tetik, durum geçişleri ve kararlar `outputs/live_events.csv` dosyasına zaman damgasıyla eklenir. Karar satırlarında aşama süreleri milisaniye cinsindendir. Aynı denetime ait satırlar `triggered_at` değerini paylaşır.

#### Manuel fotoğraf toplama

Operatör panelinde **Veri toplama** modunu açın. USB kamera hazır olduğunda kapağı yerleştirip **Kare çek** düğmesine basın. **Sağlam** veya **Kusurlu** etiketini seçip **Kaydet** düğmesine basınca fotoğraf `outputs/kapak_veri/saglam/` veya `outputs/kapak_veri/kusurlu/` altına yazılır. Önizleme sırasında ve etiketsiz çekimlerde fotoğraf dosyası oluşmaz. Bu düğmeler için Arduino bağlantısı gerekmez.

#### Geliştirirken otomatik yeniden başlatma

Önceki paneli ve canlı denetimi geliştirme sırasında birlikte izlemek için `watch_operator.py` kullanın. Canlı denetim durursa **Restart live inspection** düğmesiyle süreci yeniden çalıştırabilirsiniz.

Manuel başlattığınız canlı denetim ve Streamlit süreçlerini `Ctrl+C` ile durdurun. Ardından iki süreci tek PowerShell penceresinden başlatın:

```powershell
Set-Location 'C:\Projeler\interdisciplinary'
& '.\.venv_gpu\Scripts\python.exe' watch_operator.py --port COM9 --camera 1
```

İzleyici, takip ettiği Python, CSS ve yapılandırma dosyaları kaydedildiğinde ilgili süreci yeniden başlatır. Canlı denetimi etkileyen değişiklikleri bariyerde kapak yokken kaydedin. İzleyiciyi ve iki süreci birlikte durdurmak için `Ctrl+C` kullanın.

Komut satırından tek görüntü için:

```powershell
& '.venv_gpu\Scripts\python.exe' prototype.py predict --image 'C:\tam\yol\ornek.jpg'
```

Bu komutun sonuçları `outputs/prediction/` klasörüne yazılır. Toplu değerlendirme, eğitim ve deney komutları aşağıda yer alır.

Proje, [SuperSimpleNet uygulamasına](https://github.com/blaz-r/SuperSimpleNet) Real-IAD `bottle_cap` görüntüleri için veri işleme ve sunum katmanı ekler. Kaynak depo `98ab4d5fbdcdef528fafbc42e4b5ee15f08f5a7d` commit'inde (`official-SuperSimpleNet/`) tutulur. Anomali modeli JIMS 2025 kodunun denetimsiz ayarlarını (`adapt_cls_feat=False`) kullanır ve kapak kategorisi için eğitilir.

Projenin kendi kamerası kapağı üstten çekecek. Yerel örnek görüntülerde `C1` kapağın yüzüne doğrudan üstten bakarken `C2–C5` eğik açılardır. Bu nedenle `config.json` içinde `view: C1` seçilmiştir. C1 veri seti ile gelecekteki kamera görüntüleri arasında ışık, ölçek ve yüzey görünümü farkı yine ayrıca sınanmalıdır.

## İlk Real-IAD yerel pilotu (24 Ekim 2026)

- Yerel klasör `%USERPROFILE%\Downloads\bottle_cap\bottle_cap`, Real-IAD'ın beş kamera görünümü olan `OK/` ve `NG/` yapısıyla eşleşiyor. Read-only sayım: 2.460 OK JPG, 2.555 NG JPG ve 1.631 PNG maske. NG klasöründeki 924 JPG'nin aynı adlı PNG maskesi yok; görüntü düzeyi gerçek etiketleri ve piksel değerlendirmesi için resmî JSON esas alınmalı.
- C1 filtresinde 492 OK JPG, 511 NG klasörü JPG'si ve 264 dolu PNG maske var. NG klasörü adı, C1 görüntüsünün mutlaka görünür kusurlu olduğu anlamına gelmez. Maskesi olmayan 247 NG/C1 görüntüsünün etiketi bu pilotta belirsiz kabul edilip dışarıda bırakıldı.
- **Resmî `realiad_jsons.zip` / `bottle_cap.json` eksik.** Kullanıcının yönlendirmesiyle `outputs/local_pilot_split.json` içinde ayrı bir **yerel pilot ayrımı** üretildi. Sonuçlar resmî Real-IAD karşılaştırması olarak sunulamaz. Ayrımda 355 normal C1 eğitim, 39 normal C1 doğrulama, 98 normal ve 264 maskeyle doğrulanmış kusurlu C1 test görüntüsü bulunur. Bölme fiziksel nesne klasörüne göre yapılır ve 42 tohumuyla tekrarlanabilir.
- GPU: NVIDIA RTX 4050 Laptop, 6 GB VRAM. `.venv_gpu` adlı ayrı proje ortamı mevcut `ml-dl-gpu` ortamının kurulu PyTorch paketlerini yalnızca okur; kaynak ortamı değiştirmez. Mevcut PyTorch 2.12.1+cu130 ve torchvision 0.27.1+cu130 ile CUDA kullanılabilir. Bu sürümler resmî `requirements.txt` içindeki PyTorch 2.1.0+cu118 sürümlerinden farklıdır; model ileri/geri geçişi ve iki gerçek görüntülü kısa eğitim batch'i çalıştı.
- ImageNet `wide_resnet50_2` ağırlığı `model-cache/` altına indirildi. Bu **özellik çıkarıcısının** ön eğitimi, `bottle_cap` için eğitilmiş **SuperSimpleNet karar/segmentasyon ağırlığı** değildir.
- Çalıştırılan kontroller: kod derleme, resmî model ve kayıp fonksiyonu importu, CUDA'da 256×256 ileri geçiş, sentetik tensörle geri yayılım + bir optimizer adımı + checkpoint kaydet/yükle. Gerçek normal C1 JPG'leriyle iki batch'lik `smoke` ve ardından 5 epoch başlangıç eğitimi tamamlandı. Gerçek kusurlu C1 JPG üzerinde `predict` komutu orijinal, ısı haritası ve 1024×1024 bindirme üretti. Streamlit başlangıç ekranı AppTest ile hata vermeden açıldı; dosya yükleme ve buton akışı canlı tarayıcıda henüz sınanmadı.

### Yerel pilot ölçümü

Bu tablo resmî Real-IAD benchmark sonucu değildir. 5 epoch eğitimden sonraki ilk ve tek pilot test ölçümüdür; test sonucuna bakılarak eşik veya model seçilmedi.

| Ölçü | Sonuç |
| --- | ---: |
| Test görüntüsü | 98 normal + 264 maskeyle doğrulanmış kusurlu C1 |
| Eşik | 0,56778; 39 normal doğrulama görüntüsünün skorlarında %99 kantil |
| Görüntü AUROC / ortalama kesinlik | 0,4702 / 0,7461 |
| Precision / Recall / F1 | 1,0000 / 0,0038 / 0,0075 |
| Confusion matrix (TN, FP, FN, TP) | 98, 0, 263, 1 |
| Piksel AUROC / ortalama kesinlik | 0,9074 / 0,1010; 256×256 ızgarada |
| Piksel kusur oranı | 0,000708; piksel ortalama kesinliğini yorumlamak için taban oran |
| Ortalama model / ön işlem dahil süre | 82,7 / 106,2 ms; RTX 4050, batch size 1, 5 ısınma çalıştırması sonrası |

İlk denemede 264 kusurlu görüntünün 263'ü normal tahmin edildi; tek pozitif tahmin doğruydu. Bu sonuç, sonraki çalışmalarda görüntü düzeyindeki duyarlılığa odaklanılmasını sağladı. Test görüntülerinin 264/362'si kusurluydu; kusurlu pikseller ise tüm piksellerin yaklaşık %0,071'ini oluşturuyordu.

## Kurulum ve kullanım

### Ayrı toplu değerlendirme

`evaluate.py`, varsayılan olarak `app_checkpoint` ağırlığını ve **aynı klasördeki** `training.json` eşiğini kullanır. Eğitim yapmaz ve eşik seçmez. Önceden var olan bölme dosyası, checkpoint ve eşik dosyası gereklidir. Her çalışma `outputs/evaluations/` altında yeni bir klasöre sonuç yazar; var olan bir `--output` klasörünü kullanmayı reddeder.

```powershell
& '.venv_gpu\Scripts\python.exe' evaluate.py
```

CSV, görüntü ve piksel metrikleri, ROC/PR grafikleri, eşleşen eğitim geçmişinden kayıp grafiği ve örnek ısı haritaları üretilir. `run.json` checkpoint, eşik dosyası ve bölmenin SHA-256 değerlerini ve kapsamını kaydeder. Kategori bazlı tablo gerçek etiketli ayrım içindir; tahmin edilen kusurlu oranı gerçek üretim kusur oranı değildir. Piksel metrikleri bellek yoğun olabilir. Kısa bir çalışırlık kontrolü için:

```powershell
& '.venv_gpu\Scripts\python.exe' evaluate.py --max-per-class 2 --no-pixel-metrics
```

Bu küçük alt kümenin metrikleri performans tahmini olarak kullanılmaz. `--checkpoint` başka bir ağırlık seçer; onun yanındaki `training.json` kullanılmalıdır. Mevcut yerel bölme ve bu verilerle yapılan checkpoint seçimi keşif amaçlıdır; sonuçlar resmî Real-IAD benchmark'ı veya bağımsız son test değildir. Kendi fotoğrafları için etiketli/etiketsiz ayrı akış ve LLM raporu henüz bu komuta eklenmemiştir.

Windows PowerShell'de `C:\Projeler\interdisciplinary` klasöründen:

```powershell
$env:TORCH_HOME = (Resolve-Path 'model-cache').Path
& '.venv_gpu\Scripts\python.exe' inspect_data.py "$env:USERPROFILE\Downloads\bottle_cap\bottle_cap"
```

İlk `data` komutu yerel pilot ayrımını `outputs/local_pilot_split.json` dosyasına bir kez yazar; sonraki çalıştırmalar aynı dosyayı okur. Orijinal görüntüleri taşımaz veya değiştirmez.

```powershell
& '.venv_gpu\Scripts\python.exe' prototype.py data
& '.venv_gpu\Scripts\python.exe' prototype.py smoke
& '.venv_gpu\Scripts\python.exe' prototype.py train
& '.venv_gpu\Scripts\python.exe' prototype.py evaluate
& '.venv_gpu\Scripts\python.exe' prototype.py predict --image 'C:\tam\yol\ornek.jpg'
& '.venv_gpu\Scripts\python.exe' -m streamlit run app.py
```

`config.json`, veri yolu, kategori, görünüm, ayrım, checkpoint, görüntü boyutu, batch size, epoch ve cihaz ayarlarını içerir. `smoke` iki batch ve bir epoch işler; sonucu `outputs/smoke.json` dosyasına kaydeder. `train`, normal pilot eğitim örnekleriyle modeli eğitir ve normal doğrulama örneklerinin skorlarından 0,99 kantil eşiğini belirler.

Varsayılan 5 epoch, resmî çalışmadaki 300 epoch yerine bu donanımda başlangıç denemesi için seçildi. Karşılaştırılabilir makale sonucu sayılmamalıdır. 6 GB GPU belleği için başlangıç batch size 2'dir; bellek taşarsa `config.json` içinde 1'e indirin.

Eğitimde modelin ImageNet özellik çıkarıcısı görüntüyü özellik haritasına dönüştürür. `AnomalyGenerator`, özellik haritasının Perlin ile seçilen bölgelerine gürültü ekler. Adaptör, segmentasyon ve skor başlıkları bu örnekler üzerinden öğrenir. Tahminde gürültü üretilmez; sigmoid uygulanmış model çıktısı anomali skoru olarak kullanılır.

Çıktılar `outputs/` altına yazılır: `weights.pt`, `training.json`, doğrulama CSV'si, `test_results.csv`, `metrics.json`, `false_positives.csv`, `false_negatives.csv` ve tek görüntü için `prediction/` içindeki orijinal, ısı haritası, bindirme ve sonuç JSON'u. Isı haritası model giriş boyutundan orijinal görüntü boyutuna geri ölçeklenir. Hız ölçümleri ısınma çalıştırmalarından sonra batch size 1 ile model çıkarımı ve ön işleme dahil toplam süre olarak ayrı yazılır.

`heatmap.png` ham sigmoid haritayı gri tonlu gösterir. `overlay.png`, görüntüdeki yüksek skorlu alanları kırmızıyla vurgular; kontrast görselin okunabilirliği için ayarlanır.

## Kusur türü sınıflandırması

### SuperSimpleNet ile tür tahmini

`supersimplenet_types.py`, resmî SuperSimpleNet'in `FeatureExtractor`, `FeatureAdaptor` ve segmentasyon/karar modüllerini kullanır. İkili `fc_score` katmanı AK/HS/ZW için üç çıkışlı bir katmanla değiştirilir. Bu, **projeye özgü çok sınıflı bir uyarlamadır**; makalenin resmî bir kusur türü sınıflandırma sonucu değildir. Ana normal/kusurlu model, checkpoint ve eşikleri korunur. Eski doğrusal tür modeli karşılaştırma için diskte tutulur.

Tür modelinin eğitimi, ImageNet özellik çıkarıcısı ve yeni başlatılmış SuperSimpleNet görev katmanlarıyla yapılır. Gerçek kusur maskeleri segmentasyon kaybında, AK/HS/ZW etiketleri sınıf ağırlıklı çapraz entropide kullanılır. Sentetik anomalilere gerçek bir kusur türü atanmaması için tür kolunda sentetik anomali üretimi kapalıdır. Sentetik anomali üretimi ana anomali modelinde aynı kalır.

Eğitim ve çıkarım, **yalnız RGB görüntüsünden** bulunan kapak ön planını korur, kapak dışını siyahlaştırır ve sabit marjlı kare kırpma uygular. Ground truth maske kırpma sınırını veya giriş piksellerini belirlemez; maskeler yalnız kayıp ve kapsam kontrolünde kullanılır. Eğitimde görüntü ve maskeye birlikte yatay/dikey çevirme uygulanır. Küçük kusur pikselleri segmentasyon hedefi küçültülürken max pooling ile korunur.

```powershell
& '.venv_gpu\Scripts\python.exe' supersimplenet_types.py smoke
& '.venv_gpu\Scripts\python.exe' supersimplenet_types.py train --epochs 30 --patience 8
```

Her çalışma `outputs/experiments/supersimplenet_types/<tarih_saat>/` altında ayrı `model.pt`, `model.json`, dondurulmuş `split.json` ve tahmin CSV'leri oluşturur. En iyi kayıt doğrulama macro F1'ına göre seçilir; eşitlikte doğrulama çapraz entropisi kullanılır. Test seçimde kullanılmaz. Ayrım eski tür deneyindeki 157/53/53 kaydın aynısıdır ve daha önce incelendiği için **keşif amaçlıdır**. QS kapsam dışıdır; model değişimi oturum yanlılığının veya overfit'in giderildiği anlamına gelmez.

Arayüzde kullanılacak tür modeli `defect_type_backend` (`supersimplenet` veya eski `linear`) ve `supersimplenet_type_model` alanlarıyla seçilir. `defect_type_model` eski doğrusal model yolunu saklar. Aktif tür modelinin grafikleri aşağıdaki komutla `outputs/analysis/supersimplenet_types/` altında yeni bir klasöre yazılır:

```powershell
& '.venv_gpu\Scripts\python.exe' experiments/visualize_defect_types.py
```

**Aktif tür modeli:** `outputs/experiments/supersimplenet_types/20261103_014049_368823/model.pt`. Eğitim 24 epoch'ta erken durdu; doğrulamada seçilen kayıt epoch 16. Eğitim accuracy/macro F1 %100/1,0000; doğrulama %94,34/0,9440; 53 görüntülük keşif testi %96,23/0,9634. Testte iki ZW görüntüsü HS tahmin edildi. [Yeni performans grafikleri ve karşılaştırma](outputs/analysis/supersimplenet_types/20261103_014049_368823/README.md).

### Bilinmeyen tür çıktısı

Varsayılan yapılandırmada `defect_type_min_scores` boştur. Anomali modeli kusur gördüğünde tür modeli en yüksek skorlu adayı döndürür. Deneydeki eşiği tekrar açmak için bu alana `{"supersimplenet": 0.8084923624992371}` yazılabilir. Skor eşikten düşükse Streamlit **Bilinmeyen tür (unknown)**, JSON ise `predicted_type: "unknown"` gösterir. Eşik açıkken JSON ayrıca eşik, en yüksek skorlu aday ve üç sınıfın skorlarını saklar.

Eşik seçimi ve karşılaştırma aşağıdaki komutla tekrarlanabilir. Varsayılan seçim, bilinen türlerin doğrulama setinde en az %95 kapsama sağlayan en yüksek gözlenen skordur. Bu deney mevcut tür ağırlıklarını kullanır ve eşiği yalnız doğrulama skorlarından belirler. Önceki zorunlu atama ve yeni kural aynı test örnekleri üzerinde ölçülür. Ayrıca arayüzdeki anomali checkpoint'iyle hangi kusurların tür aşamasına ulaştığı kaydedilir.

```powershell
& '.venv_gpu\Scripts\python.exe' experiments/evaluate_unknown_types.py
```

Sonuçlar `outputs/experiments/unknown_types/` altında yeni bir klasöre yazılır. `unknown` düşük skor nedeniyle tür atamasından kaçınmayı gösterir. Keşif kontrolündeki tek QS örneği eşiği geçen bir AK skoru aldı.

11 otomatik kontrol geçti. Aktif SuperSimpleNet tür modeliyle normal, kusurlu, eksik tür modeli ve bozuk tür modeli AppTest senaryolarının dördü de geçti; iki gerçek örnekte ana anomali skoru ve ısı haritası tür tahmininden önce/sonra aynı kaldı. Kayıt: `outputs/defect_type_verification/20261103_015748_803159/verification.json`. Yeni ön işlemin kapak dışı kuralıyla doğal çözünürlükte yapılan iki arka plan müdahalesinde 53/53 standartlaştırılmış test girdisi aynı kaldı; bu kontrol yeni ışık/kamera oturumu genellemesi değildir ve önceki RGB256 müdahalesinin birebir tekrarı değildir.

### Önceki doğrusal model ve karşılaştırma kayıtları

[İki tür modelinin aynı görüntülerde yan yana karşılaştırması](outputs/analysis/supersimplenet_types/20261103_014049_368823/model_comparison.png)

Mevcut akışa ikinci bir adım eklendi: **görüntü → SuperSimpleNet normal/kusurlu kararı ve ısı haritası → kusurluysa tür tahmini**. SuperSimpleNet eğitimi, ağırlıkları, eşikleri ve mevcut `evaluate.py` sonuçları aynı şekilde kullanılır. Normal kararda tür modeli çalışmaz. Tür modeli eksikse veya hata verirse normal/kusurlu sonucu korunur.

`defect_types.py`, donmuş ImageNet özellikleri üzerinde ayrı bir `StandardScaler + LogisticRegression` modeli eğitir. Verideki kodlar aynen kullanılır: **AK (65), HS (125), ZW (73)**. **QS (1)** için eğitim/doğrulama/test ayrımı yapılamadığı için QS desteklenmez. QS veya yeni bir kusur öğrenilen sınıflardan birine atanabilir; tür modeli bilinmeyen kusurları ayırt ettiğini iddia etmez. Sınıf skorları kalibre edilmiş güven değerleri değildir.

```powershell
& '.venv_gpu\Scripts\python.exe' defect_types.py train
& '.venv_gpu\Scripts\python.exe' -m streamlit run app.py
```

Tür eğitimi mevcut `local_pilot_split.json` dosyasını değiştirmez. Önceki keşif testindeki etiketli kusurlu görüntülerden, **yalnızca tür modeli için** fiziksel nesne bazında, her sınıfta yaklaşık %60 eğitim / %20 doğrulama / %20 test ayrımı oluşturur. Ölçekleyici ve sınıflandırıcı yalnızca yeni eğitim bölümüne uydurulur; model ayarları sabittir. Bu görüntüler önceki çalışmalarda incelendiğinden sonuçlar **keşif amaçlıdır; bağımsız son test veya resmî benchmark değildir**. Tür metrikleri gerçek kusurlu görüntüler içindir; normal/kusurlu kararındaki hataları içeren uçtan uca başarıyı ölçmez. Eski `evaluate.py` dosyasındaki `class_summary.csv` ise her gerçek tür için normal/kusurlu kararlarını özetlemeye devam eder.

Eski doğrusal model çıktıları `outputs/defect_type_classifier/` altındadır: `model.npz`, `model.json`, `split.json`, `validation_predictions.csv`, `test_predictions.csv`. Manifest doğruluk, macro F1, sınıf bazlı precision/recall/F1, karışıklık matrisi, kaynak ayrımın ve korunmuş anomali ağırlıklarının SHA-256 kayıtlarını içerir. Komut mevcut çıktı klasörünün üzerine yazmayı reddeder. Yeni bir denemede `--output` ile yeni klasör seçin; `defect_type_backend: linear` seçiliyken arayüzdeki modeli `config.json` içindeki `defect_type_model` belirler.

Arayüzde “Tahmin et” düğmesi kusurlu bir görüntü için türü ve sınıf skorlarını da gösterir. `prototype.py predict` çıktısına ayrı `defect_type` alanı eklenir; önceki skor, karar ve görseller korunur. Yalnızca tür modelini denemek için (girdi kusurlu varsayılır):

```powershell
& '.venv_gpu\Scripts\python.exe' defect_types.py predict --image 'C:\tam\yol\kusurlu.jpg'
& '.venv_gpu\Scripts\python.exe' -m unittest discover -s tests -v
```

İlk tür modeli 157 eğitim, 53 doğrulama ve 53 keşif test görüntüsüyle kaydedildi. Doğrulama doğruluğu %96,23, macro F1 0,9630; keşif testinde 53/53 doğru sınıflandırma elde edildi. Bu sayılar yalnızca AK/HS/ZW tür ayrımı içindir ve yukarıdaki bağımsızlık sınırlarıyla yorumlanmalıdır.

**3 Kasım 2026 sızıntı/overfit incelemesi:** kayıtlı nesne kimliği, dosya yolu, dosya içeriği ve RGB pikseli düzeyinde bölümler arası birebir tekrar bulunmadı; ölçekleyicinin eğitim verisine uydurulduğu kod ve sayısal kontrollerle desteklendi. Klasörler dışında fiziksel kimlik kayıtları bulunmadığından gerçek nesne bağımsızlığı tamamen doğrulanamadı.

Eğitim accuracy'si %100; yalnız geliştirme verisinde (210 görüntü; eski 53 test hariç) 3 farklı tohumla nesne gruplu 5-fold ortalaması %96,50, macro F1 0,9642. Ancak her türün zamanca ilk %20'sini ayıran tanılamada accuracy %80,95'e düştü. Mevcut modelin aynı 53 test görüntüsünde, RGB256 maskesindeki işaretli kusur piksellerini kaldırmadan kapak dışı siyahlaştırıldığında accuracy %69,81 oldu. Yalnız zaman bilgisiyle ayrı bir tanılama modeli %100, işaretli kusur içermeyen dört köşeyle ayrı model %77,36 test accuracy'si elde etti. Zaman asıl modele girmez; bu kontroller çekim bağlamının türle ilişkisini ve mevcut modelin arka plan müdahalesine duyarlılığını gösterir. Müdahale de dağılım değişimi oluşturduğundan tek başına nedensellik kanıtı değildir. **Rastgele ayrımda güçlü sonuç alınması, yeni oturum/kamera genellemesini veya overfit olmadığını kanıtlamaz.**

İnceleme ve görseller: [sızıntı/overfit raporu](outputs/analysis/defect_type_audit/20261103_010312_687058/README.md). Mevcut modeller, eşikler, ayrımlar ve tarihsel sonuçlar korundu; tanılama modelleri uygulamadaki modelin yerine geçirilmedi.

Yedi otomatik test geçti. `experiments/verify_defect_types.py` ile gerçek normal ve kusurlu örnekte tür tahmininden önce/sonra anomali skoru ve ısı haritasının aynı kaldığı doğrulandı. Streamlit AppTest'te normal, kusurlu, eksik tür modeli ve bozuk tür modeli senaryolarının dördü de geçti. Eski iki checkpoint, eşik manifestleri, veri ayrımı ve `evaluate.py` için dosya özetleri eşleşti. Kontrol kaydı: `outputs/defect_type_verification/20261103_000144_494277/verification.json`. Bu arayüz kontrolleri programatik olarak yapıldı; canlı tarayıcıdaki dosya yükleme davranışı ayrıca sınanmadı.

### Grafik ve analiz çıktıları

Mevcut `outputs/analysis/` klasörü analiz görselleri için kullanılır. Tür sınıflandırmasının grafikleri `outputs/analysis/defect_type_classifier/<tarih_saat>/` altında toplanır. Her çalıştırma yeni bir klasör oluşturur; eski analizler korunur. Model dosyaları `outputs/defect_type_classifier/`, normal/kusurlu toplu değerlendirmeleri `outputs/evaluations/` altında kalır.

```powershell
& '.venv_gpu\Scripts\python.exe' experiments/visualize_defect_types.py
```

Komut mevcut tahmin CSV'lerini okur; accuracy, F1 ve karışıklık matrislerini yeniden hesaplayıp kayıtlı metriklerle doğrular. Eğitim yapmaz. PNG ve SVG olarak dört görsel üretir: birleşik performans özeti, iki karışıklık matrisi, genel accuracy/F1 ve tür başına precision/recall/F1. Aynı klasörde metrik CSV'leri, yanlış sınıflandırmalar, kaynak özetlerini içeren JSON ve görselleri açıklayan README bulunur.

İlk görsel çıktı: [performans özeti ve dosyalar](outputs/analysis/defect_type_classifier/20261103_005700_840180/README.md). Kaynaklar aynı kaldığında yalnızca bu komutun ürettiği görselleri yenilemek için `--output <mevcut_görsel_klasörü> --refresh` kullanılabilir.

## Sınırlar ve sonraki adımlar

Bu yerel ayrım resmî JSON'un yerine geçmez. Resmî [Real-IAD veri sayfasından](https://huggingface.co/datasets/Real-IAD/Real-IAD) `realiad_jsons.zip` sağlandığında `config.json` içindeki `split_mode` alanını `official`, `split_json` alanını ZIP'in tam yolu, `output_dir` ve `checkpoint` alanlarını da ayrı sonuç yolları yapıp resmî karşılaştırmayı ayrı çalıştırın. Yerel pilotta 247 maskesiz NG/C1 görüntüsünün etiketi bilinmediğinden bu örnekler kullanılmaz; bu örnek seçimi test dağılımını etkiler. Piksel skoru 256×256 giriş ızgarasında hesaplanır. Karar eşiği normal doğrulama örneklerinden geldiği için tahminin üretimde güvenilirliği ayrıca sınanmalıdır.

Kendi kamera görüntülerine geçerken çekim oturumunu ve fiziksel kapağı birlikte tanımlayan kimlikler tutun; aynı kapağın farklı açılarını/tekrarlı karelerini bölümler arasında ayırmayın. Önce gerçek normal görüntülerle yeniden eğitim, sonra bağımsız kusurlu test ve maske etiketleriyle değerlendirme yapın. Veri dağılımı, ışık ve kamera değişimleri için ayrı doğrulama gerekir.

## Kaynaklar ve araçlar

- [SuperSimpleNet resmî kodu](https://github.com/blaz-r/SuperSimpleNet), commit `98ab4d5fbdcdef528fafbc42e4b5ee15f08f5a7d`; [ICPR 2024 / JIMS 2025 açıklaması](https://github.com/blaz-r/SuperSimpleNet#readme).
- [Real-IAD proje sayfası](https://realiad4ad.github.io/Real-IAD/) ve [veri kartı](https://huggingface.co/datasets/Real-IAD/Real-IAD).
- Codex, resmî kodu incelemek, veri envanterini çıkarmak ve adaptör kodu ile belgeleri yazmak için kullanıldı.
