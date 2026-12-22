# Karışık marka kapak pilotu — 8 Aralık 2026

Amaç, mevcut Real-IAD detektörüyle kendi kamera fotoğraflarından eğitilen geçici SuperSimpleNet detektörünü aynı iki Güzelpınar karesinde karşılaştırmaktı.

## Veri ve eğitim

- Piksel içeriği birebir aynı olan üç WhatsApp kopyası ayrı örnek olarak sayılmadı.
- Karışık marka havuzuna 10 sağlam fotoğraf alındı. Betik 8 fotoğrafı eğitimde, 2 fotoğrafı karar eşiğini belirlemede kullandı. Eğitim 5 epoch sürdü.
- Havuz dosyaları: `demo-altın.jpeg`, `demo-erikli.jpeg`, `demo-hamidiye.jpeg`, `demo-hayat-üstten.jpeg`, `demo-hayat2.jpeg`, `demo-kirmizi.jpeg` ve `WhatsApp Image 2026-12-08 at` ile başlayan `16.35.19`, `16.40.50`, `16.41.28`, `16.57.06` saatli JPEG dosyaları.
- İki Güzelpınar karesi eğitim ve eşik havuzunun dışında tutuldu. Bunların aynı fiziksel kapağın önce ve sonra fotoğrafları olup olmadığı doğrulanmadı. Havuzdaki fiziksel kapak kimlikleri de ayrıca doğrulanmadı.
- Geçici model, ImageNet özellik çıkarıcısıyla yeniden eğitildi. Real-IAD detektör ağırlıklarından devam edilmedi ve kusur türü sınıflandırıcısı eğitilmedi.

## Ölçülen sonuçlar

| Güzelpınar fotoğrafı | Beklenen | Real-IAD skoru ve kararı | Geçici model skoru ve kararı |
|---|---|---|---|
| `WhatsApp Image 2026-12-08 at 16.56.36.jpeg` | Sağlam | 1,000000 · Kusurlu | 0,680587 · Sağlam |
| `kusurlu-guzelpinar-cizik-ezik.jpeg` | Kusurlu | 1,000000 · Kusurlu | 0,758966 · Kusurlu |

Real-IAD karar eşiği **0,108465**, geçici modelin iki sağlam doğrulama karesinden belirlenen eşiği **0,719582**. Geçici model bu iki kareyi ayırdı. Örnek sayısı genel başarı oranı çıkarmak için yetersiz. Kadraj ve arka plan farkları da bu karşılaştırmada kontrol edilmedi.

Her iki karede Real-IAD haritasının **%100’ü**, geçici model haritasının **%0’ı** 0,99 ve üzeri skor aldı. **0,99 yalnızca doygunluk kontrolü.** Kusurun konumu için referans maske veya örtüşme ölçümü kullanılmadığından, haritanın çizik ve eziği doğru yerde gösterip göstermediği henüz bilinmiyor.

Geçici ağırlıklar ve eşik dosyası oturum sonunda otomatik silindi. Streamlit’in etkin ağırlık dosyası, eşik dosyası ve `config.json` dosyasının içeriklerinin değişmediği dosya özetleriyle doğrulandı.
