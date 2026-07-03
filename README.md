# Surucu Uyku Tespiti ve Pekistirmeli Ogrenme

Bu proje iki katmandan olusur:

1. Goruntu isleme modeli goz bolgesinden "goz acik olasiligi" uretir.
2. Pekistirmeli ogrenme ajani bu algiyi zaman icinde kullanip hangi seviyede mudahale edecegine karar verir.

Yeni tasarim, basit bir "kapaliysa alarm" sisteminden daha ileri gider. Ortam artik gizli bir yorgunluk dinamiği simule eder ve ajanin eylemleri sonraki durumu etkiler. Bu sayede problem daha gercek bir RL kontrol gorevine benzer.

## Proje Yapisi

- `model_utils.py`: Model yukleme, on isleme ve veri seti yardimcilari
- `goz_test_arayuz_mobilenet.py`: Tek goruntu ile CNN tahmini
- `rl_goz_env.py`: Gizli yorgunluk seviyesi ve cok seviyeli mudahale kullanan RL ortami
- `rl_train.py`: DQN ajan egitimi
- `rl_test.py`: RL model degerlendirmesi
- `live_driver_monitor.py`: Canli kamera + CNN + RL karar sistemi
- `mobilnetEgitimKodu.py`: Goz acik/kapali CNN modelini yeniden egitmek icin

## Kurulum

```powershell
cd c:\Users\Nidasu\Desktop\pekistirmeli_ogrenme
python -m pip install -r requirements.txt
```

## Kullanim

CNN arayuzu:

```powershell
python goz_test_arayuz_mobilenet.py
```

RL egitimi:

```powershell
python rl_train.py
```

RL degerlendirme:

```powershell
python rl_test.py
```

Canli kamera:

```powershell
python live_driver_monitor.py
```

Video ile test:

```powershell
python video_driver_monitor.py "C:\video_yolu\ornek.mp4"
```

Video yolu verilmezse dosya secme penceresi acilir.

## Yeni RL Tasarimi

Ortamda gozlenen degiskenler:

- anlik uykululuk skoru
- normalize goz kapanma suresi
- son penceredeki esneme sayisi
- onceki alarm seviyesi
- alarm cooldown kalan sure
- son penceredeki ortalama kapali goz olasiligi
- son penceredeki maksimum kapali goz olasiligi
- son aksiyonlardaki guclu alarm orani

Gizli ortam durumu:

- `fatigue_level`: surucunun ic yorgunluk seviyesi
- `alert_cooldown`: onceki mudahalelerin gecici toparlayici etkisi

Aksiyonlar:

- `0`: hicbir sey yapma
- `1`: hafif uyari
- `2`: guclu alarm

Odul mantigi:

- kritik riskte guclu alarm pozitif odul getirir
- kritik riski gormezden gelmek buyuk ceza getirir
- orta riskte hafif uyari daha uygun kabul edilir
- guvenli durumda gereksiz guclu alarm ceza alir
- cok sik guclu alarm ek ceza alir
- cooldown bitmeden yeniden guclu alarm istemek ceza alir

Not: RL state yapisi degistiginde DQN modelini yeniden egitmek gerekir:

```powershell
python rl_train.py
```

Yeni alarm state yapisi icin kayitli RL modeli `drowsiness_dqn_alarm_v2.zip` olarak uretilir.

## Canli Sistem Davranisi

Canli modda:

- CNN goz bolgesinden aciklik olasiligi uretir
- RL ajan `Normal`, `Uyari`, `Guclu Alarm` seviyelerinden birini secer
- `Guclu Alarm` secilse bile ses hemen calmaz
- varsayilan olarak goz en az `1.5` saniye kapali kaldiginda ses devreye girer
- alarm caldiktan sonra varsayilan `5` saniyelik cooldown boyunca yeni sesli alarm verilmez

Bu kurgu, kisa goz kirpmalari ile gercek uyku riskini ayirmaya yardimci olur.

## Notlar

- Veri seti `veriseti/gozuacik_goz` ve `veriseti/gozukapali_goz` altinda olmali
- Model yukleme katmani birden fazla kayitli model formatini otomatik dener
- RL ortami halen goruntu veri setinden ornekler kullanir; daha da guclu bir sistem icin sirali video verisi sonraki mantikli adimdir
