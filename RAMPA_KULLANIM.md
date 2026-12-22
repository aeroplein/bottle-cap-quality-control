# Rampa • Fiziksel deney

## Bağlantı ve ön kontrol

1. Eski operatör ve seri monitör açıksa kapat. [Operatoru-Baslat.cmd](Operatoru-Baslat.cmd) dosyasını çalıştır. Bu başlatıcı yeni paneli yalnız yerel bilgisayarda açar. Eski watch_operator.py doğrudan çalıştırılırsa yeni deney kayıtları ve süre sınırı kullanılmaz.
2. Kamera indeksini seç. **Camera preview only** ile bir kapak yerleştir. Arduino açılmadan merkezleme kontrolünü gör. Boş rampada kapak algılanmadığını da kontrol et. Mesafe, hizalama, ışık ve netliği ayarla. **Disconnect**.
3. Deney modunu, COM portunu, kamerayı ve modeli seç. Sağlam komutunu Arduino yazılımıyla eşleştir. Varsayılan 1 sağlam, 0 kusurlu. Arduino 115200 baud ile satır sonunda yeni satır bulunan TETIK mesajını göndermeli, karşılığında tek ASCII baytını okumalı.
4. **Connect**. Model yüklenmeden ve geçiş hazırlanmadan kapak gönderme. İlk olarak bilinen bir sağlam ve bir kusurlu kapakla akışı dene. Komut ve bölmeyi ayrı kontrol et. Deneme oturumunu kapatıp ana ölçüm için tekrar bağlan. Her bağlantı yeni oturum açar.

## Her geçişte

- **New cap** ile fiziksel işareti, gerçek etiketi ve varsa kusur türlerini gir. ID'yi farklı bir kapakta tekrar kullanma. Sonraki geçişlerde kayıtlı ID'yi seç. Önceki fotoğraf adları fiziksel işaret olarak varsayılmadı.
- **Prepare pass** düğmesine bas. **Ready for trigger** mesajını bekle. Tek kapak gönder. Geçiş numarası oturum ve kapak bazında otomatik artar.
- Çıkıştan sonra gördüğün bölmeyi, sıkışmayı veya görülmedi seçeneğini işaretle. Modelin kararına göre tahmin yürütme. Sonraki kapağı bu işlem bittikten sonra hazırla.
- Varsayılan 5 saniye, tetikten merkezdeki kapağın bulunmasına kadar olan pencereyi sınırlar. Model hesaplama ve servo hareketi bu sınıra dahil değildir. Süre dolduğunda karar gönderilmez. Arduino hâlâ aynı komutu bekliyorsa ve aynı kapak sabitse **Retry** ile tekrar görüntü al. Yeni tetik gönderme. **Cancel** bağlantıyı kapatır. Arduino'nun beklemesini ve rampayı fiziksel olarak sıfırla. Yazılım mekanizmayı kendiliğinden boşaltmaz.
- Arduino tarafında daha kısa bir bekleme süresi veya otomatik yönlendirme varsa deney öncesi uyumunu kontrol et. Yazılımın gönderdiği bayt fiziksel sonucun kanıtı değildir.
- **Automatic** modda her tetik için fotoğraf ve karar kaydı yapılır. Gerçek etiket ve fiziksel bölme bu modda toplanmaz. Tarayıcıyı kapatmak servisi durdurmayabilir. Oturum sonunda **Disconnect**.

## Sonuçlar

Bağlantıyı kestikten sonra **Experiment report** görünümünden oturumu seç. Geçişleri ve özeti CSV olarak indir. [Yerel kayıtlar](outputs/station) içinde records.sqlite ve geçiş ID'siyle adlandırılmış PNG kareleri bulunur. Veritabanını ve kareleri birlikte sakla. Kamera kare vermediyse fotoğraf üretilemez. Süre aşımında son mevcut görüntü kaydedilir. Yeniden denemeler ayrı satırdır.

İlk geçiş özeti yalnız ilk denemeyi içerir. Tüm denemeler özeti tekrarları da kapsar. Model doğruluğu gerçek etiketi ve kararı olan satırlarda, mekanik uyum komutu ve gözlenen çıkışı olanlarda, uçtan uca oran etiketi ve gözlenen çıkışı olanlarda hesaplanır. Sıkışmalar başarısızdır. Gözlenmeyen geçişleri ve zaman aşımlarını ayrıca say. Sensör hiç TETIK iletmezse geçiş oluşmaz. Bu eksikleri belirlemek için planlanan geçişleri ayrıca say.

## Yeniden üretim

- [Karar karşılaştırması](outputs/station_replay.csv) eski tekil kararlarla yeni ResNet18 ve Combined OR kararlarının 60/60 uyuştuğunu gösterir. Bu kıyas merkezleme kontrolünü atlar. Yüzey puanında küçük farklar vardır. Kamera ön kontrolünde eski 60 karenin 49'u kabul edilmiştir.
- ResNet18 paketi outputs/station_resnet_v1.npz yerel çıktı dizinindedir. Başka bilgisayara taşırken model önbelleğini, config.json ve iki SSN ağırlık dizinini de taşı. Paketi yeniden oluşturmak ve pilot kararlarını kontrol etmek için proje kökünde .venv_gpu/Scripts/python.exe station_model.py komutu çalışır. Bu işlem paketi ve karşılaştırma dosyasını yeniden yazar.
- Donanımsız test komutu: .venv_gpu/Scripts/python.exe -X utf8 -m unittest discover -s tests -p "test_station*.py"
