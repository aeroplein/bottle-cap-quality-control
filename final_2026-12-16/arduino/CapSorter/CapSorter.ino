#include <Servo.h>
#include <util/atomic.h>

Servo durdurucuServo, yolSeciciServo;
const int irDijitalPin = A0;
const int servo1Pin = 9, servo2Pin = 10;
const int kapali = 79, acik = 135;
const int yolSaglam = 79;   // Açılış ve sağlam kararı, sol çıkış açık
const int yolKusurlu = 141; // Sol çıkış kapalı, sağ açık
const unsigned long bariyerMs = 800;
const unsigned long yolBeklemeMs = 250;
const unsigned long bosKalmaMs = 100;

enum Durum { HAZIR, KARAR_BEKLE, YOL_YERLESME, GECIS, BOSALMA_BEKLE };
Durum durum = BOSALMA_BEKLE;
unsigned long baslangic, bosBaslangic;
bool bosSayiliyor = false;

void yolSec(int hedef) {
  yolSeciciServo.write(hedef);
  Serial.print(F("D10 "));
  Serial.println(hedef);
}

void setup() {
  Serial.begin(115200);
  pinMode(irDijitalPin, INPUT);
  // İlk servo darbesinden önce iki kanalın da başlangıç hedefini ayarla.
  ATOMIC_BLOCK(ATOMIC_RESTORESTATE) {
    durdurucuServo.attach(servo1Pin, 500, 2400);
    durdurucuServo.write(kapali);
    yolSeciciServo.attach(servo2Pin, 500, 2400);
    yolSeciciServo.write(yolSaglam);
  }
  Serial.println(F("CAP2 READY"));
}

void loop() {
  unsigned long simdi = millis();
  bool kapakVar = digitalRead(irDijitalPin) == LOW;
  // Bekleyen tetik yoksa eski komutlar bariyeri açmasın.
  int karar = Serial.available() ? Serial.read() : -1;
  if (karar == '?') {
    Serial.println(kapakVar ? F("A0 LOW") : F("A0 HIGH"));
  }
  switch (durum) {
    case HAZIR:
      if (kapakVar) {
        durum = KARAR_BEKLE;
        Serial.println(F("CAP2"));
        Serial.println("TETIK");
      }
      break;
    case KARAR_BEKLE:
      if (karar == '1' || karar == '0') {
        Serial.print(F("ACK "));
        Serial.print((char)karar);
        Serial.print(' ');
        yolSec(karar == '1' ? yolSaglam : yolKusurlu);
        baslangic = simdi;
        durum = YOL_YERLESME;
      }
      break;
    case YOL_YERLESME:
      if (simdi - baslangic >= yolBeklemeMs) {
        durdurucuServo.write(acik);
        baslangic = simdi;
        durum = GECIS;
      }
      break;
    case GECIS:
      if (simdi - baslangic >= bariyerMs) {
        durdurucuServo.write(kapali);
        // Geçen kapağı itmemek için yol seçiciyi son açıda bırak.
        bosSayiliyor = false;
        durum = BOSALMA_BEKLE;
      }
      break;
    case BOSALMA_BEKLE:
      if (kapakVar) {
        bosSayiliyor = false;
      } else if (!bosSayiliyor) {
        bosBaslangic = simdi;
        bosSayiliyor = true;
      } else if (simdi - bosBaslangic >= bosKalmaMs) {
        durum = HAZIR;
      }
      break;
  }
}
