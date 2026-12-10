# Boya Formülleri için Tek Yönlü MANOVA

Çok Değişkenli İstatistiksel Teknikler dersi Python ödevi. Üç farklı boya formülü arasında, iki karakteristik birlikte ele alındığında anlamlı bir fark olup olmadığı **Wilks Lambda** testiyle incelenir. Tüm hesaplamalar (matris işlemleri, determinant, ters matris, F / t / χ² dağılımları) **hiçbir harici kütüphane kullanılmadan**, yalnızca Python'un standart kütüphanesiyle yazılmıştır. NumPy, SciPy veya pandas yoktur.

## Problem

Tekstil üreticisi bir firma, kumaşların boyanmasında kullanılan 3 farklı boya formülü üzerinde çalışmaktadır. Her formülle üretilen kumaşlardan 5'er adet alınmış ve 2 karakteristik ölçülmüştür. Çok değişkenli normal dağılım varsayımı altında formüller arasında fark var mıdır? Fark varsa, farka neden olan karakteristiği bulunuz. (Σ₁ = Σ₂ = Σ₃ varsayımı ile)

| A formülü | | B formülü | | C formülü | |
|:-:|:-:|:-:|:-:|:-:|:-:|
| **x₁** | **x₂** | **x₁** | **x₂** | **x₁** | **x₂** |
| 5 | 22 | 4 | 16 | 8 | 25 |
| 7 | 21 | 5 | 15 | 9 | 27 |
| 6 | 19 | 6 | 17 | 12 | 25 |
| 9 | 18 | 5 | 12 | 9 | 22 |
| 10 | 17 | 7 | 14 | 9 | 26 |
| **Σ = 37** | **Σ = 97** | **Σ = 27** | **Σ = 74** | **Σ = 47** | **Σ = 125** |

k = 3 grup, p = 2 değişken, nᵢ = 5, N = 15

## Hipotezler

- **H₀:** μ₁ = μ₂ = μ₃ (ortalama vektörleri aynı)
- **H₁:** En az bir μⱼ farklı

## Yöntem

**1. Ortalama vektörleri**

x̄ᵢ = (1/nᵢ) Σⱼ xᵢⱼ ve genel ortalama x̄ = (1/N) Σᵢ Σⱼ xᵢⱼ

**2. Gruplar arası (B) ve gruplar içi (W) matrisleri**

```
B = Σᵢ nᵢ (x̄ᵢ - x̄)(x̄ᵢ - x̄)ᵀ
W = Σᵢ Σⱼ (xᵢⱼ - x̄ᵢ)(xᵢⱼ - x̄ᵢ)ᵀ = Σᵢ (nᵢ - 1) Sᵢ
T = B + W
```

**3. S matrisleri**

Her grup için örneklem kovaryans matrisi Sᵢ = (xᵢⱼ - x̄ᵢ)(xᵢⱼ - x̄ᵢ)ᵀ toplamı / (nᵢ - 1); ortak (pooled) kovaryans matrisi S_pooled = W / (N - k).

**4. Wilks Lambda**

```
Λ = |W| / |B + W| = |W| / |T|
```

Λ küçüldükçe gruplar arası farkın büyük olduğu anlaşılır.

**5. F dönüşümü** (p = 2 ve k ≥ 2 için kesin dağılım)

```
F = [(1 - √Λ) / √Λ] · [(N - k - 1) / (k - 1)]  ~  F(2(k - 1), 2(N - k - 1))
```

Kodda genel durum için Rao'nun F yaklaşımı kullanılır; p ≤ 2 veya k ≤ 3 olduğunda bu formül yukarıdaki kesin dönüşüme indirgenir. Ayrıca kontrol amacıyla Bartlett χ² yaklaşımı da raporlanır:

```
χ² = -[N - 1 - (p + k) / 2] · ln Λ  ~  χ²(p(k - 1))
```

**6. Farka neden olan karakteristik**

H₀ reddedilirse her değişken için tek değişkenli ANOVA yapılır ve gruplar arası ikili farklar için Bonferroni eşzamanlı güven aralıkları hesaplanır:

```
Fᵢ = [Bᵢᵢ / (k - 1)] / [Wᵢᵢ / (N - k)]

(x̄ₖᵢ - x̄ₗᵢ) ± t_{N-k}(α / (p·k·(k - 1))) · √[(Wᵢᵢ / (N - k)) · (1/nₖ + 1/nₗ)]
```

Sıfırı içermeyen aralık, o karakteristikte iki formülün farklı olduğunu gösterir.

## Sonuçlar

| | Değer |
|---|---|
| x̄_A, x̄_B, x̄_C | (7.4, 19.4), (5.4, 14.8), (9.4, 25.0) |
| x̄ (genel) | (7.4, 19.7333) |

```
B = [  40.0000   102.0000 ]     W = [  31.6000  -15.4000 ]     T = [  71.6000    86.6000 ]
    [ 102.0000   260.9333 ]         [ -15.4000   46.0000 ]         [  86.6000   306.9333 ]

S_A = [  4.30  -3.70 ]   S_B = [  1.30  -0.15 ]   S_C = [ 2.30  0.00 ]   S_pooled = [  2.6333  -1.2833 ]
      [ -3.70   4.30 ]         [ -0.15   3.70 ]         [ 0.00  3.50 ]              [ -1.2833   3.8333 ]
```

| İstatistik | Değer |
|---|---|
| \|W\| | 1216.4400 |
| \|T\| = \|B + W\| | 14476.8667 |
| Λ | **0.084026** |
| F | **13.4738** |
| Serbestlik dereceleri | (4, 22) |
| F tablo (α = 0.05) | 2.8167 |
| p-değeri | 1.07 × 10⁻⁵ |
| Bartlett χ² | 28.4812 (sd = 4, tablo = 9.4877) |

**Karar:** F = 13.4738 > F₀.₀₅(4, 22) = 2.8167 olduğundan **H₀ reddedilir.** Boya formüllerinin ortalama vektörleri arasında istatistiksel olarak anlamlı fark vardır.

### Farka neden olan karakteristik

| Değişken | F | sd | F tablo | p | Sonuç |
|---|---|---|---|---|---|
| x₁ | 7.5949 | (2, 12) | 3.8853 | 0.0074 | anlamlı |
| x₂ | 34.0348 | (2, 12) | 3.8853 | 0.00001 | anlamlı |

Bonferroni aralıkları (t = 3.1527):

| Karşılaştırma | x₁ farkı | x₁ aralığı | x₂ farkı | x₂ aralığı |
|---|---|---|---|---|
| A - B | 2.0 | [-1.236, 5.236] | 4.6 | **[0.696, 8.504]** |
| A - C | -2.0 | [-5.236, 1.236] | -5.6 | **[-9.504, -1.696]** |
| B - C | -4.0 | **[-7.236, -0.764]** | -10.2 | **[-14.104, -6.296]** |

**Yorum:** Farklılığa her iki karakteristik de katkı yapmaktadır, ancak baskın olan **x₂**'dir: x₂ bakımından üç formülün tamamı birbirinden farklıdır ve F değeri (34.03) çok daha büyüktür. x₁ bakımından ise yalnızca B ve C formülleri arasında anlamlı fark vardır.

Programın tam çıktısı [docs/output.txt](docs/output.txt) dosyasındadır.

## Not: Lambda formülü

Wilks Lambda'nın payında **|W|** (gruplar içi) bulunur: Λ = |W| / |B + W|. Pay olarak |B| alınırsa gruplar arası fark büyüdükçe oran da büyür ve test ters yorumlanır.

## Proje Yapısı

```
dye-formula-manova/
├── data/
│   └── dye_formulas.csv     Ölçüm verileri (formül, x1, x2)
├── manova/
│   ├── linalg.py            Matris işlemleri, determinant, ters matris
│   ├── distributions.py     F, t ve χ² dağılımları ve kritik değerler
│   ├── dataset.py           CSV okuma
│   ├── analysis.py          B, W, T, S matrisleri, Wilks Λ, F, takip testleri
│   └── report.py            Adım adım Türkçe rapor
├── tests/                   unittest testleri
├── docs/output.txt          Örnek çıktı
└── main.py                  Çalıştırma noktası
```

## Çalıştırma

Python 3.8 veya üzeri yeterlidir, kurulum gerekmez.

```bash
python3 main.py
```

Farklı anlam düzeyi veya farklı veri dosyası ile:

```bash
python3 main.py --alpha 0.01
python3 main.py --data baska_veri.csv
```

CSV biçimi: ilk sütun grup adı, diğer sütunlar değişkenler. Program herhangi bir grup ve değişken sayısıyla çalışır.

## Testler

```bash
python3 -m unittest discover -s tests -t . -v
```

41 test şunları doğrular:

- Matris işlemleri (çarpım, determinant, ters matris, tekil matris kontrolü)
- Kritik değerlerin istatistik tablolarıyla uyumu (F, t, χ²)
- Grup toplamlarının ders notlarındaki değerlerle (37, 97, 27, 74, 47, 125) eşleşmesi
- B, W, T, Sᵢ ve S_pooled matrislerinin elle hesaplanan değerleri
- T = B + W eşitliği ve S_pooled'ın Sᵢ'lerin ağırlıklı ortalaması olması
- Λ, F, serbestlik dereceleri ve H₀ kararı
- Tek değişkenli F testleri ve Bonferroni aralıkları
- Aynı gruplar için Λ = 1 olması, hatalı girdilerin reddedilmesi
- Komut satırı çıktısı
