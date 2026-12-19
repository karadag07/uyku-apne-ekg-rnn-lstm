# EKG ile Uyku Apnesi Tespiti — RNN vs LSTM

Derin öğrenme dersi ödevi. Tek kanallı gece EKG kaydının her **dakikası** için "apne var / yok"
ikili sınıflandırması; aynı koşullarda **sade RNN (SimpleRNN)** ile **LSTM** karşılaştırılıyor.

## Sonuç (özet)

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
- **LSTM, RNN'den açıkça daha iyi.** AUC 0.75'e karşı 0.55; RNN neredeyse rastgele tahmin düzeyinde (0.5).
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

Bu deneyin tüm çıktıları `results/kayit_norm/` altında: metrikler, grafikler (ROC, karmaşıklık matrisleri, kayıp, gece çizelgesi) ve modeller.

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
   3 seed'in toplamıdır; yüzdeler satır bazındadır.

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
```

- Tüm ayarlar `config.yaml`'da. Yollar proje köküne göre çözülüyor.
- Colab'da klasörü yükleyip aynı komutlar çalıştırılabilir; GPU varsa TensorFlow onu otomatik kullanır.
- Bu sonuçların ortamı: Python 3.13.9, TensorFlow 2.22.0 (CPU), wfdb 6.3.0, scikit-learn 1.10.0.

## Sınırlılıklar

- **Küçük veri: 35 kişi.** Test seti yalnızca 7 kişi. Hangi kişinin teste düştüğü sonucu belirgin biçimde
  etkiliyor (kayıt bazında doğruluk %25–83). Tek bir bölmeden çıkan sayılar geniş bir belirsizlik taşıyor.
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
  Bazı kayıtlarda (a02, a06, a12, b05) çok sayıda kaçırılmış veya yanlış atış var.

## Gelecek çalışma

- **5-fold kişi bazlı çapraz doğrulama.** Tüm 35 kişi bir kez test edilir, sonuçların tek bölmeye bağımlılığı azalır.
- **1D-CNN + LSTM.** CNN kısa yerel örüntüleri (tek döngü), LSTM dakikalar arası ilişkiyi öğrenir.
  Ham EKG'den öznitelik öğrenmek de denenebilir.
- Kayıt bazında normalizasyonun **çapraz doğrulamayla** teyidi ve ek öznitelikler (EDR: EKG'den türetilen solunum sinyali).
- **Akıllı saat verisi.** PPG'den elde edilen nabız aralıklarıyla aynı yöntem, evde tarama için.

## Klasör yapısı

```
config.yaml              tüm ayarlar
src/utils.py records.py  ortak yardımcılar, kayıt okuma
src/download.py preprocess.py dataset.py models.py train.py evaluate.py compare.py
notebooks/explore.ipynb  veri keşfi
results/metrics/         split.json, preprocess_report.csv, train_runs.csv, history_*.csv,
                         per_seed.csv, summary.csv, per_record.csv, normalizasyon_*.csv
results/kayit_norm/      ek deney (metrics/, figures/, models/)
results/figures/         png grafikler (300 dpi)
results/models/          .keras modeller (git'e girmez)
data/raw, data/processed (git'e girmez)
```
