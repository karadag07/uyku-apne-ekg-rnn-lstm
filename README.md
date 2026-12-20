# EKG ile Uyku Apnesi Tespiti — RNN vs LSTM

Derin öğrenme dersi ödevi. Tek kanallı gece EKG kaydının her **dakikası** için "apne var / yok"
ikili sınıflandırması; aynı koşullarda **sade RNN (SimpleRNN)** ile **LSTM** karşılaştırılıyor.

## Sonuç (özet)

> **Güncelleme (10 seed + 5-fold kişi bazlı çapraz doğrulama):** Aşağıdaki ilk tablolar tek bölme ve 3 seed'le
> elde edildi. Aynı deneyler 10 seed ve 5-fold CV ile tekrarlandı; güncel ve daha güvenilir sonuçlar
> [Sağlamlık analizi](#sağlamlık-analizi-10-seed-ve-5-fold-kişi-bazlı-çapraz-doğrulama) bölümünde.
> Kısaca: kişi bazlı normalizasyonla (v2) LSTM, RNN'den tutarlı biçimde iyi (CV AUC 0.815'e karşı 0.627);
> ana deneyde (v1) aradaki fark 3 seed'de göründüğünden küçük. Ayrıntılı rapor: `results/rr_esik_karsilastirma.html`.

Test seti: eğitimde hiç görülmemiş **7 kişi**, 3.311 dakika. Değerler 3 farklı seed'in ortalaması ± standart sapması.

| Metrik (eşik 0.5) | RNN | LSTM |
|---|---|---|
| **ROC-AUC** | 0.549 ± 0.083 | **0.754 ± 0.044** |
| Doğruluk (accuracy) | 0.670 ± 0.066 | **0.711 ± 0.078** |
| Duyarlılık (sensitivity) | 0.370 ± 0.208 | **0.676 ± 0.124** |
| Özgüllük (specificity) | **0.798 ± 0.121** | 0.726 ± 0.091 |
| Kesinlik (precision) | 0.444 ± 0.095 | **0.522 ± 0.095** |
| F1 | 0.383 ± 0.166 | **0.586 ± 0.093** |

Doğrulama setinde Youden J ile seçilen eşikle (RNN 0.380 ± 0.064, LSTM 0.408 ± 0.084):

| Metrik (Youden eşiği) | RNN | LSTM |
|---|---|---|
| Doğruluk | 0.469 ± 0.154 | 0.564 ± 0.093 |
| Duyarlılık | 0.637 ± 0.059 | 0.759 ± 0.102 |
| Özgüllük | 0.397 ± 0.234 | 0.480 ± 0.177 |
| Kesinlik | 0.330 ± 0.093 | 0.394 ± 0.044 |
| F1 | 0.428 ± 0.071 | 0.514 ± 0.019 |

Tüm sayılar `results/metrics/summary.csv` ve `per_seed.csv` dosyalarından alınmıştır.

**Yorum.**
- **LSTM, RNN'den açıkça daha iyi** (bu 3 seed'de). AUC 0.75'e karşı 0.55; RNN neredeyse rastgele tahmin düzeyinde (0.5).
  *Not:* 10 seed ve 5-fold CV'de bu ana deneydeki (v1) fark küçüldü (CV'de +0.080 AUC, 5 fold'un 4'ünde LSTM önde;
  10 seed'de +0.052). Farkın büyük ve tutarlı olduğu yer kişi bazlı normalizasyon (v2). Bkz. Sağlamlık analizi.
  Beklenen sonuç bu: girdi 300 adımlık (5 dk) bir dizi ve apnenin izi, 30–60 saniyede bir tekrarlayan
  kalp hızı dalgalanması. Sade RNN'de hata geriye yayılırken her adımda aynı matrisle çarpılır
  ve uzak adımların katkısı sönümlenir (**kaybolan gradyan**). LSTM'in kapıları (unut / giriş / çıkış)
  ve hücre durumu, bilgiyi ve gradyanı uzun süre taşıyabilir.
- Bunu eğitim eğrileri de destekliyor: RNN'in doğrulama kaybı 2.–4. epoch'tan sonra hiç iyileşmedi
  ve en iyi değeri 0.625–0.632 arasında kaldı. Eğitim kaybı bile 0.661'in altına inmedi
  (LSTM: 0.361–0.525). Yani RNN ezberleyemiyor bile; diziden öğrenmekte zorlanıyor. LSTM ise 3., 12. ve 18. epoch'larda 0.515–0.636'ya indi.
- **Ama mutlak başarı orta düzeyde.** LSTM test AUC'si 0.75, ve seed'ler arası fark büyük:
  LSTM duyarlılığının std'si 0.12, RNN'inki 0.21. Literatürde aynı veri için kişi bazlı
  değerlendirmede daha yüksek değerler raporlanıyor. Buradaki model kasıtlı olarak sade tutuldu ve
  yalnızca 23 kişiyle eğitildi.
- **Youden eşiği bu sefer işe yaramadı.** Doğrulamadan seçilen eşik (~0.4) duyarlılığı artırdı,
  ama özgüllük ve doğrulukta düşürdü. Doğrulama seti yalnızca 5 kişi olduğu için orada en iyi
  görünen eşik test kişilerine taşınmıyor.
- **Hatalar kişiye bağlı.** `per_record.csv`'deki kayıt bazında LSTM doğruluğu %25 ile %83 arasında.
  Kontrol kaydı c07'nin (gerçek apne %0.9) dakikalarının %75'ine apne dendi. a08'de (%38 apne) ise
  neredeyse hiç apne tahmini yok (%2.6). Bkz. aşağıdaki ek deney.

## Ek deney: kayıt bazında normalizasyon

Hata analizinde test kişilerinin bazılarında taban değerlerin eğitim dağılımının çok dışında olduğu görüldü.
a08, a15 ve a16'da ortalama R-genliği eğitim ortalamasından +2.6 ile +3.5 std uzakta. Genlik apneden çok
elektrot yerleşimine bağlı. Bu yüzden her kayıt **kendi** ortalama ve std'siyle z-score'landı
(`python src/train.py --all --norm kayit`, `python src/evaluate.py --norm kayit`, `python src/compare.py`).

Geri kalan her şey aynı tutuldu: bölme, model, hiperparametreler, seed'ler ve eğitimden hesaplanan sınıf ağırlıkları.

| Test, eşik 0.5, 3 seed | RNN eğitimden norm. | RNN kayıt bazında | LSTM eğitimden norm. | LSTM kayıt bazında |
|---|---|---|---|---|
| ROC-AUC | 0.549 ± 0.083 | 0.627 ± 0.049 | 0.754 ± 0.044 | **0.829 ± 0.035** |
| Doğruluk | 0.670 ± 0.066 | 0.639 ± 0.055 | 0.711 ± 0.078 | **0.808 ± 0.029** |
| Duyarlılık | 0.370 ± 0.208 | 0.410 ± 0.166 | **0.676 ± 0.124** | 0.662 ± 0.107 |
| Özgüllük | 0.798 ± 0.121 | 0.738 ± 0.133 | 0.726 ± 0.091 | **0.871 ± 0.033** |
| Kesinlik | 0.444 ± 0.095 | 0.419 ± 0.084 | 0.522 ± 0.095 | **0.691 ± 0.054** |
| F1 | 0.383 ± 0.166 | 0.397 ± 0.075 | 0.586 ± 0.093 | **0.673 ± 0.062** |

![Normalizasyon karşılaştırması](results/figures/normalizasyon_karsilastirma.png)

- **LSTM belirgin biçimde iyileşti:** AUC 0.754 → 0.829, doğruluk 0.711 → 0.808, özgüllük 0.726 → 0.871.
  Seed'ler arası std de küçüldü. En büyük düzelme yanlış alarmlarda: c07 kontrol kaydında LSTM doğruluğu
  %24.8'den %97.6'ya çıktı. a08 %64.5 → %74.8, a15 %77.0 → %84.6. a16 ise %76.9'dan %61.8'e düştü
  (`results/metrics/normalizasyon_kayit_bazinda.csv`).
- **RNN az değişti:** AUC 0.549 → 0.627, ama doğruluk düştü. Sorun girdinin ölçeği değil, uzun diziden öğrenememe.
- **Ana karşılaştırma değişmedi, aksine güçlendi:** iki normalizasyonda da LSTM, RNN'den yaklaşık 0.2 AUC önde.
- **Dikkat 1, transdüktif:** Test kaydının kendi etiketsiz sinyali normalizasyonda kullanılıyor. Etiket sızıntısı yok,
  ama "normalizasyon yalnızca eğitimden" kuralı esnetiliyor. Pratikte bir gecelik kayıt tamamlandıktan sonra
  skorlanması gerekir; bu bir tarama aracı için makul.
- **Dikkat 2, sonradan yapılan deney:** Bu deney test sonuçları görüldükten sonra tasarlandı. Hiperparametre
  ayarlanmadı ve tek bir değişiklik yapıldı, ama yine de sonuç hafif iyimser olabilir. Kesin doğrulama için
  kişi bazlı çapraz doğrulamada tekrarlanmalı. **Ana sonuç olarak eğitimden normalizasyon raporlandı.**
- **CV ile tekrarlandı:** 5-fold kişi bazlı CV'de kayıt bazında normalizasyonlu LSTM'in AUC'si 0.815 ± 0.056
  (35 kişinin havuz AUC'si 0.803). 3 seed'deki 0.829'a yakın; yani sonuç tek bölmeye özgü görünmüyor.

Bu deneyin tüm çıktıları `results/kayit_norm/` altında: metrikler, grafikler (ROC, karmaşıklık matrisleri, kayıp, gece çizelgesi) ve modeller.

## Sağlamlık analizi: 10 seed ve 5-fold kişi bazlı çapraz doğrulama

Tek bölme ve 3 seed'den çıkan sayılar, hangi seed'in ve hangi 7 kişinin teste düştüğüne çok duyarlıydı. Bu yüzden
iki deney (**v1**: normalizasyon eğitimden, **v2**: kayıt bazında normalizasyon) iki şekilde tekrarlandı
(`src/saglamlik.py`). Model, hiperparametreler ve RR üst sınırı (2 s) aynı.

- **10 seed:** aynı sabit bölme (test a08, a10, a15, a16, b01, c07, c10), seed 0–9. Seed 0–2 mevcut sonuçlardan alındı,
  3–9 yeni eğitildi.
- **5-fold CV:** 35 kayıt gruplara göre orantılı 5 kata bölündü. Her katta test 7 kayıt (4a + 1b + 2c), doğrulama 5,
  eğitim 23 kayıt; her kayıt tam bir kez testte. Seed 0–2. Bölmeler `results/saglamlik/cv/folds.json`'da.
- Toplam 176 yeni eğitim, ~9.5 saat saf eğitim (CPU). Youden eşiği her eğitimde **doğrulama** tahminlerinden seçildi
  (200 eğitimin hepsinde yeniden hesaplanarak doğrulandı).

**5-fold CV** (önce fold içinde 3 seed ortalaması, sonra 5 fold'un ortalaması ± std; std kişi grupları arası değişkenliği gösterir):

| Eşik 0.5 | v1 RNN | v1 LSTM | v2 RNN | v2 LSTM |
|---|---|---|---|---|
| ROC-AUC | 0.632 ± 0.146 | 0.712 ± 0.100 | 0.627 ± 0.054 | **0.815 ± 0.056** |
| Doğruluk | 0.619 ± 0.124 | 0.700 ± 0.081 | 0.617 ± 0.037 | **0.759 ± 0.058** |
| Duyarlılık | 0.496 ± 0.194 | 0.502 ± 0.174 | 0.467 ± 0.123 | **0.697 ± 0.151** |
| Özgüllük | 0.711 ± 0.149 | **0.827 ± 0.069** | 0.703 ± 0.056 | 0.810 ± 0.089 |
| Kesinlik | 0.529 ± 0.191 | 0.629 ± 0.095 | 0.515 ± 0.065 | **0.711 ± 0.087** |
| F1 | 0.480 ± 0.138 | 0.537 ± 0.136 | 0.455 ± 0.103 | **0.683 ± 0.076** |
| Havuz AUC (35 kişi) | 0.590 ± 0.025 | 0.673 ± 0.038 | 0.624 ± 0.009 | **0.803 ± 0.028** |

**10 seed** (sabit bölme, 10 seed'in ortalaması ± std):

| Eşik 0.5 | v1 RNN | v1 LSTM | v2 RNN | v2 LSTM |
|---|---|---|---|---|
| ROC-AUC | 0.686 ± 0.108 | 0.738 ± 0.059 | 0.635 ± 0.058 | **0.799 ± 0.081** |
| Doğruluk | 0.672 ± 0.054 | 0.689 ± 0.066 | 0.659 ± 0.039 | **0.755 ± 0.108** |
| Duyarlılık | 0.632 ± 0.219 | 0.690 ± 0.098 | 0.399 ± 0.222 | **0.721 ± 0.102** |
| Özgüllük | 0.688 ± 0.123 | 0.689 ± 0.099 | **0.772 ± 0.135** | 0.770 ± 0.179 |
| Kesinlik | 0.469 ± 0.071 | 0.498 ± 0.074 | 0.450 ± 0.075 | **0.611 ± 0.112** |
| F1 | 0.520 ± 0.128 | 0.574 ± 0.065 | 0.386 ± 0.125 | **0.648 ± 0.070** |

![Sağlamlık: ROC-AUC üç aşamada](results/figures/saglamlik_auc_asamalar.png)

**Yorum.**
- **v2'de LSTM, RNN'den tutarlı biçimde iyi:** CV'de AUC farkı +0.188 ve LSTM 5 fold'un 5'inde önde;
  10 seed'de +0.164 (10 seed'in 9'unda önde). Bu, kaybolan gradyan açıklamasıyla uyumlu.
- **v1'de fark küçük ve kararsız:** CV'de +0.080 (5 fold'un 4'ünde LSTM önde), 10 seed'de +0.052 (10'un 6'sında).
  3 seed'deki +0.205'lik fark büyük ölçüde o seed'lere özgüymüş.
- **3 seed yetmiyordu:** v2 LSTM ilk 3 seed'de 0.829, 10 seed'de 0.799; seed 5 tek başına 0.587'de kaldı.
- **Kişiler arası fark büyük:** v2 LSTM'de (CV) kayıt bazında doğruluk 0.29–0.97. En zor kayıtlar ağır apneli
  a18, a02 ve a09; kontrol grubu (c) ortalama 0.85. Kişinin gerçek apne oranı ile modelin tahmini oran arasındaki
  korelasyon r = 0.70.
- **İstatistik hakkında temkin:** Eşleştirilmiş Wilcoxon testinde v2 için p < 0.05 çıkıyor, ama 10 seed'in hepsi
  aynı 7 test kişisini kullandığı için bu p değeri yalnız eğitim rastgeleliğini ölçer. CV'de bağımsız kişi grubu
  sayısı 5; fold düzeyinde 5/5'lik bir sonuç bile işaret testinde en fazla p = 0.0625 verir. Bu yüzden v2'deki
  LSTM üstünlüğü "her fold'da tekrarlanan, tutarlı bir eğilim" olarak okunmalı, kesin kanıt olarak değil.

## Ek deney: RR üst sınırı 3 s

Apne sonunda kalp belirgin yavaşlayabildiği (bradikardi) için 2 s sınırının gerçek apne bilgisini sildiği düşünüldü;
üst sınır 3 s'ye çıkarılıp tüm deneyler aynı koşullarla tekrarlandı. 3 s ile 3.496 RR daha az atıldı ve
170 dakika geri geldi (137'si apne; hepsi a02, a06, a12, a17'den).

| ROC-AUC | v1 RNN | v1 LSTM | v2 RNN | v2 LSTM |
|---|---|---|---|---|
| 5-fold CV, 2 s | 0.632 ± 0.146 | 0.712 ± 0.100 | 0.627 ± 0.054 | 0.815 ± 0.056 |
| 5-fold CV, 3 s | 0.647 ± 0.152 | 0.701 ± 0.149 | 0.623 ± 0.062 | 0.769 ± 0.088 |
| 10 seed, 2 s | 0.686 ± 0.108 | 0.738 ± 0.059 | 0.635 ± 0.058 | 0.799 ± 0.081 |
| 10 seed, 3 s | 0.744 ± 0.080 | 0.738 ± 0.090 | 0.614 ± 0.051 | 0.803 ± 0.053 |

![RR üst sınırı 2 s ve 3 s, 5-fold CV](results/figures/rr_2s_3s_cv_auc.png)

- **2 s ile 3 s arasında AUC farkı gösterilemedi:** 8 eşleştirilmiş AUC karşılaştırmasında en küçük p = 0.229.
  Bu "eşitler" demek değil; bu veriyle bir farkı ayırt edemiyoruz demek.
- CV'de v2 LSTM'in 3 s'deki düşüşü (−0.046) büyük ölçüde AUC'si 0.65'in altına çöken 3 eğitimden geliyor;
  çöken çiftler çıkarılınca fark −0.001.
- Eşik 0.5'teki davranış da tutarlı değil: 10 seed'de 3 s daha az "apne" diyor (özgüllük ↑, duyarlılık ↓),
  CV'de yön tersine dönüyor.
- **Karar:** 2 s ana sonuç olarak kaldı (`config.yaml`: `rr_max: 2.0`). 3 s'nin 3 seed'lik çıktıları
  `results/ek_deney_rr3/`, 10 seed ve CV çıktıları `results/saglamlik/*/rr3/` altında.

## Grafikler

| | |
|---|---|
| ![ROC](results/figures/roc_karsilastirma.png) | ![Metrikler](results/figures/metrik_bar.png) |
| ![Karmaşıklık RNN](results/figures/confusion_rnn.png) | ![Karmaşıklık LSTM](results/figures/confusion_lstm.png) |
| ![Kayıp RNN](results/figures/loss_rnn.png) | ![Kayıp LSTM](results/figures/loss_lstm.png) |

![Gece zaman çizelgesi](results/figures/gece_zaman_cizelgesi.png)

Veri keşfi: `kesif_ekg_1dk.png`, `kesif_gece_kalp_hizi.png`, `kesif_model_girdisi.png` (`notebooks/explore.ipynb`).

## Veri

- [PhysioNet Apnea-ECG Database v1.0.0](https://physionet.org/content/apnea-ecg/1.0.0/), açık lisans.
- Dakikalık apne etiketi (`.apn`) olan **35 öğrenme kaydı**: a01–a20 (belirgin apne), b01–b05 (sınırda),
  c01–c10 (kontrol). EKG 100 Hz, tek kanal; `.qrs` makine üretimi atış konumları.
- Toplam 17.045 etiketli dakika: %38.2 apne, %61.8 normal. Gruplara göre apne oranı a %62.2, b %10.9, c %0.3.

## Yöntem

1. **Ön işleme** (`src/preprocess.py`)
   - `.qrs` işaretleri gerçek R-tepesinin ~40 ms önünde (QRS başlangıcı). Her işaret ±50 ms içindeki en büyük
     |EKG| noktasına kaydırıldı. Mutlak değer kullanıldı, çünkü a10'da EKG ters kutuplu.
   - RR aralığı (s) ve R-tepe genliği (|mV|) çıkarıldı. 0.3 s altı / 2.0 s üstü RR'ler atıldı.
     Ardından 5 atışlık median filtre uygulandı.
   - Her etiketli dakika için ±2 dk bağlam (toplam 5 dk). Bu pencere iki seri için de 1 Hz'e kübik spline ile
     yeniden örneklendi → **300 adım × 2 öznitelik**.
   - 627 dakika (%3.7) atıldı. 143'ü kaydın başına/sonuna sığmadı, 125'inde çok az geçerli atış vardı
     (5 dk'da <150), 359'unda 10 s'den uzun atışsız boşluk vardı. Boşluklar çoğunlukla a02, a06 ve a12'de;
     bunlar orijinal `.qrs`'deki kaçırılmış atışlardan kaynaklanıyor.
   - Kalan **16.418 örnek**: %37.7 apne.
2. **Bölme** (`src/dataset.py`)
   - **Kişiye (kayda) göre** bölme, a/b/c gruplarına göre orantılı: eğitim 23 (13/3/7),
     doğrulama 5 (3/1/1), test 7 (4/1/2) kayıt. `split_seed = 42`, sonuç `results/metrics/split.json`'da.
   - Üç küme arasında ortak kayıt olmadığı `assert` ile kontrol ediliyor.
   - Z-score normalizasyonu ve sınıf ağırlıkları (`balanced`: N 0.846, A 1.222) **yalnızca eğitimden** hesaplandı.
3. **Model** (`src/models.py`): `Input(300,2) → Cell(64, seq) → Dropout(0.3) → Cell(64) → Dropout(0.3)
   → Dense(32, relu) → Dense(1, sigmoid)`. `Cell` ya SimpleRNN ya LSTM; başka hiçbir fark yok.
   RNN 14.657, LSTM 52.289 parametre.
4. **Eğitim** (`src/train.py`)
   - Adam (lr 1e-3), binary cross-entropy, batch 64, en fazla 50 epoch.
   - EarlyStopping: val_loss izleniyor, patience 7, en iyi ağırlıklar geri yükleniyor.
   - class_weight kullanıldı; seed'ler 0, 1, 2.
   - CPU'da RNN ~10 s/epoch, LSTM ~20 s/epoch. Toplam eğitim ~23 dk.
5. **Değerlendirme** (`src/evaluate.py`): eşik 0.5 ve doğrulamadan Youden J eşiği. Karmaşıklık matrisleri
   3 seed'in toplamıdır; yüzdeler satır bazındadır. Tahminler önbelleğe alınır; önbellek yalnızca model
   dosyasından yeniyse kullanılır (model yeniden eğitilirse tahminler yeniden hesaplanır).
6. **Sağlamlık** (`src/saglamlik.py`): 10 seed ve 5-fold kişi bazlı CV; her eğitimin metrikleri, seed'i, fold'u,
   test kayıtları ve süresi `results/saglamlik/<çalışma>/rr<sınır>/runs.csv`'ye yazılır. Kesilirse kaldığı yerden devam eder.
   `src/dongu.py` her eğitimi ayrı bir süreçte çalıştırır (az RAM'li makinede bellek birikmesini önler).
   `src/rapor_html.py` tüm karşılaştırmayı `results/rr_esik_karsilastirma.html`'e, `src/sekil_saglamlik.py`
   iki özet grafiği `results/figures/`'a yazar.

## Çalıştırma

```bash
py -3.13 -m venv .venv && .venv\Scripts\activate      # Linux/Colab: python -m venv .venv
pip install wfdb numpy scipy pandas scikit-learn tensorflow matplotlib seaborn pyyaml ipykernel
python src/download.py      # 35 kayıt -> data/raw (~200 MB)
python src/preprocess.py    # -> data/processed/*.npz
python src/dataset.py       # -> results/metrics/split.json
python src/train.py --all   # 2 model x 3 seed (önce: --all --epochs 2 --trial)
python src/evaluate.py      # -> results/metrics/*.csv, results/figures/*.png
# Ek deney: aynı komutlar --norm kayit ile (çıktılar results/kayit_norm/), sonra python src/compare.py
python src/dongu.py seed10  # 10 seed (rr 2 s ve 3 s, v1 ve v2) -> results/saglamlik/seed10/
python src/dongu.py cv      # 5-fold CV -> results/saglamlik/cv/   (tek süreçte: python src/saglamlik.py --calisma cv)
python src/rapor_html.py    # -> results/rr_esik_karsilastirma.html
python src/sekil_saglamlik.py  # -> results/figures/saglamlik_auc_asamalar.png, rr_2s_3s_cv_auc.png
```

- Tüm ayarlar `config.yaml`'da. Yollar proje köküne göre çözülüyor.
- Colab'da klasörü yükleyip aynı komutlar çalıştırılabilir; GPU varsa TensorFlow onu otomatik kullanır.
- Bu sonuçların ortamı: Python 3.13.9, TensorFlow 2.22.0 (CPU), wfdb 6.3.0, scikit-learn 1.10.0.

## Sınırlılıklar

- **Küçük veri: 35 kişi.** Test seti yalnızca 7 kişi. Hangi kişinin teste düştüğü sonucu belirgin biçimde
  etkiliyor (kayıt bazında doğruluk %25–83). Tek bir bölmeden çıkan sayılar geniş bir belirsizlik taşıyor.
  5-fold CV bunu kısmen azaltıyor, ama fold'lar arası std hâlâ büyük (v1 LSTM AUC ± 0.100) ve kişiler arası
  fark seed'ten ve RR sınırından gelen farklardan çok daha büyük.
- **İstatistiksel güç düşük.** 10 seed aynı 7 test kişisini paylaşıyor; CV'de bağımsız kişi grubu 5. Raporlanan
  p değerleri keşif amaçlı; çok sayıda test yapıldığı için tek tek p < 0.05 sonuçları şansla da çıkabilir.
- **Kararsız eğitimler.** Bazı eğitimler çöküyor: 5-fold CV'de 3 s · v1 · LSTM · fold 1 · seed 2 eğitimi AUC 0.392'de
  kaldı ve eşik 0.5'te yalnızca 1 dakikaya "apne" dedi, o da yanlış (TP = 0). Bu eğitimde F1 formülü 0/0 verdiği için
  kayıtta tanımsız (NaN); HTML raporda F1 = 2TP/(2TP+FP+FN) tanımıyla 0 alındı (dışlansaydı o hücrenin CV F1
  ortalaması 0.571, 0 ile 0.542). v2 LSTM'de de AUC'si 0.65'in altında kalan 5 eğitim var (2 s'de 2, 3 s'de 3).
- **2 s seed 0–2 model dosyaları yok.** 3 s yeniden eğitimi aynı klasöre yazınca üzerlerine yazıldı (`.keras` git'te
  tutulmuyor). Tahminleri, metrikleri ve eğitim kayıtları git etiketi `rrmax-2s`'te ve `results/`'ta tam.
- **Neden kişiye göre bölme?** Bir kişinin ardışık dakikaları birbirine çok benzer. Dakikaları rastgele
  karıştırsaydık model aynı kişinin komşu dakikalarını eğitimde görüp testte "hatırlardı". Sonuç
  yapay olarak yüksek çıkardı ve modelin **yeni bir hastada** nasıl çalışacağını göstermezdi.
- **Kişiler arası taban farkı.** Test kayıtlarının bazılarında ortalama R-genliği eğitim dağılımının çok dışında
  (+3.5 std'ye kadar). Ek deneyde kayıt bazında normalizasyon bunu büyük ölçüde giderdi; LSTM AUC'si 0.829'a çıktı.
  Ancak bu deney transdüktif ve sonradan tasarlandı (bkz. Ek deney).
- **Teşhis aracı değil, tarama denemesi.** Dakika bazında %71–81 doğruluk klinik karar için yetersiz.
  Bu çalışma, EKG'den türetilen RR dizisinin apne hakkında bilgi taşıdığını ve LSTM'in bunu RNN'den
  iyi yakaladığını gösteren bir deneme. Klinik tanı polisomnografi ile konur.
- **Etiketler.** Etiketler uzman tarafından dakika bazında verilmiş; `.qrs` atışları ise makine üretimi.
  Bazı kayıtlarda (a02, a06, a12, b05) çok sayıda kaçırılmış veya yanlış atış var. Bu yüzden 2–3 s arası
  RR'lerin gerçek bradikardi mi, kaçırılmış atım mı olduğu ayırt edilemiyor (bkz. Ek deney: RR üst sınırı 3 s).

## Gelecek çalışma

- ~~5-fold kişi bazlı çapraz doğrulama~~ ve kayıt bazında normalizasyonun CV ile teyidi **yapıldı** (bkz. Sağlamlık analizi).
  Sıradaki adım: daha çok seed'li CV ve eşiğin de iç içe (nested) CV ile seçilmesi.
- **1D-CNN + LSTM.** CNN kısa yerel örüntüleri (tek döngü), LSTM dakikalar arası ilişkiyi öğrenir.
  Ham EKG'den öznitelik öğrenmek de denenebilir.
- Ek öznitelikler (EDR: EKG'den türetilen solunum sinyali); `.qrs`'deki artefakt işaretlerinin (`|`) atım listesinden çıkarılması.
- **Akıllı saat verisi.** PPG'den elde edilen nabız aralıklarıyla aynı yöntem, evde tarama için.

## Klasör yapısı

```
config.yaml              tüm ayarlar
src/utils.py records.py  ortak yardımcılar, kayıt okuma
src/download.py preprocess.py dataset.py models.py train.py evaluate.py compare.py
src/saglamlik.py dongu.py rapor_html.py sekil_saglamlik.py   10 seed, 5-fold CV, HTML rapor, sunum grafikleri
notebooks/explore.ipynb  veri keşfi
results/metrics/         split.json, preprocess_report.csv, train_runs.csv, history_*.csv,
                         per_seed.csv, summary.csv, per_record.csv, normalizasyon_*.csv
results/kayit_norm/      ek deney (metrics/, figures/, models/)
results/figures/         png grafikler (300 dpi)
results/models/          .keras modeller (git'e girmez)
results/saglamlik/       seed10/ ve cv/ (rr2 = ana, rr3 = ek deney; runs.csv, preds/, history/), cv/folds.json
results/ek_deney_rr3/    RR üst sınırı 3 s ile 3 seed'lik sonuçlar (results/ ile aynı yapı)
results/rr_esik_karsilastirma.html   2 s / 3 s ve sağlamlık raporu
data/raw, data/processed, data/processed_rr2, data/processed_rr3 (git'e girmez)
```
