# Hamidiye kamera pilotu

Bu deneme, kendi kameramızla çekilmiş sağlam kapaklarla SuperSimpleNet anomali detektörünü eğitir. Her fiziksel kapaktan bir üstten fotoğraf kullan. Bu eğitim gerçek kusur maskesi istemez ve kusur türü sınıflandırıcısını eğitmez.

Proje kökünde PowerShell'den çalıştır:

```powershell
& '.\.venv_gpu\Scripts\python.exe' .\experiments\hamidiye_kamera_pilotu\saglam_kapaklarla_gecici_anomali_egitimi.py 'C:\kapak-denemesi\saglam'
```

10 sağlam fotoğraf verirsen 8'i eğitimde, 2'si karar eşiğini belirlemede kullanılır. Modelin kararını ölçmek için eğitim ve eşik seçiminde yer almayan fiziksel kapakları ayrı klasörlerde ver:

```powershell
& '.\.venv_gpu\Scripts\python.exe' .\experiments\hamidiye_kamera_pilotu\saglam_kapaklarla_gecici_anomali_egitimi.py 'C:\kapak-denemesi\saglam' --test-saglam 'C:\kapak-denemesi\test-saglam' --test-kusurlu 'C:\kapak-denemesi\test-kusurlu'
```

Terminal her test fotoğrafının kararını, skorunu ve haritadaki yüksek skor oranını gösterir. Deneme ağırlığı ve eşik dosyası sistemin geçici klasöründe tutulur ve komut bittiğinde temizlenir. Streamlit yapılandırması ve Real-IAD ağırlıkları yerinde kalır.
