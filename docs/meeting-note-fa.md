# یادداشت جلسهٔ ۲۰ دقیقه‌ای — CXL-CCL

**هدف:** در ۲۰ دقیقه، سؤال‌های اصلی، کارهای انجام‌شده، نتایج benchmark، محدودیت‌ها و قدم بعدی را ساده توضیح بدهم.  
**تاریخ:** ۱۱ دسامبر ۲۰۲۶

---

## خلاصهٔ دو دقیقه‌ای (اگر وقت کم شد)

- کار ما بر پایهٔ مقالهٔ **CXL-CCL** است: GPUها داده‌های collective را از طریق یک **CXL shared memory pool** رد و بدل می‌کنند.
- در مقاله، داده همیشه اول به **HBM** کپی می‌شود. سؤال ما این بود: **آیا همیشه لازم است؟**
- سه کار کردیم: مدل ظرفیت HBM + چهار سیاست `stage/direct/reuse/promote`، پیاده‌سازی **ReduceScatter**، و یک profiler واقعی برای اندازه‌گیری reuse در benchmarkها.
- نتیجه: برای دادهٔ یک‌بارمصرف، `direct` حافظهٔ HBM را صفر می‌کند ولی زمان را زیاد بهتر نمی‌کند. برای دادهٔ پرتکرار `stage` بهتر است. زیر فشار HBM، `promote` حدود **۲۱٪** در مدل، **۳۴٪** در VectorAdd و **۳۸٪** در GEMM بهتر است.
- قدم بعدی: **near-memory reduction**، مسیر **CXL→L2**، و اتصال به مدل کامل حافظهٔ MGPUSim.

---

## برنامهٔ ۲۰ دقیقه

| زمان | موضوع |
|---|---|
| ۰–۲ | مسئله و مقاله |
| ۲–۶ | جواب سؤال‌های شما |
| ۶–۱۰ | چه چیزی پیاده کردیم |
| ۱۰–۱۵ | نتایج benchmark |
| ۱۵–۱۸ | محدودیت‌ها |
| ۱۸–۲۰ | قدم بعدی و تصمیم‌ها |

---

## ۱) مسئله و مقاله (۲ دقیقه)

مقالهٔ **CXL-CCL** می‌گوید به‌جای RDMA، از یک **CXL memory pool** مشترک برای collective communication استفاده کنیم.

مقاله سه مشکل را حل می‌کند:

- interleaving داده بین چند CXL device؛
- هم‌زمانی write و read با chunking؛
- هم‌زمانی cross-node با **Doorbell** به‌جای lock سنگین.

نکتهٔ مهم برای ما: در مقاله، GPU مستقیماً از CXL نمی‌خواند. مسیر این است:

```text
HBM تولیدکننده → CXL pool → HBM گیرنده → compute
```

یعنی همیشه یک کپی به HBM داریم.

سؤال ما:

> **آیا برای همهٔ داده‌ها باید این کپی را انجام دهیم؟**

سه حالت را بررسی کردیم:

- دادهٔ یک‌بارمصرف؛
- دادهٔ پرتکرار؛
- وقتی HBM تنگ است.

---

## ۲) جواب سؤال‌های شما (۴ دقیقه)

| سؤال | جواب ساده |
|---|---|
| **وقتی HBM پر شود، GPU از CXL می‌خواند؟** | نه به‌صورت خودکار. HBM حافظهٔ اصلی GPU است، نه cache. در CXL-CCL داده با DMA به HBM کپی می‌شود. خواندن مستقیم از CXL نیاز به مسیر سخت‌افزاری دارد که GPUهای فعلی معمولاً ندارند. در مدل، ظرفیت HBM را explicit کردیم و اگر جا نباشد، fallback به direct می‌شود. |
| **کدام سریع‌تر است: HBM، CPU memory یا CXL؟** | برای GPU، HBM سریع‌ترین است. برای CPU، local DRAM در مقاله حدود ۲۱۴ns و CXL حدود ۶۵۸ns است. CXL برای ظرفیت و اشتراک خوب است، نه برای کمترین تأخیر. GPU↔CXL در مقاله حدود ۲۰GB/s است. |
| **دسترسی به CPU memory یا CXL memory؟** | برای CPU، local DRAM سریع‌تر است. برای GPU، هر دو از PCIe می‌آیند؛ local DRAM معمولاً سریع‌تر است، ولی CXL بزرگ‌تر و بین چند host قابل‌اشتراک است. برای حافظهٔ remote، CXL می‌تواند بهتر از RDMA باشد. |
| **دادهٔ یک‌بارمصرف را مستقیم از CXL بخوانیم؟** | ایدهٔ خوبی است و در مقاله نیست. در مدل به‌صورت `direct` و `promote` پیاده شد. برای دادهٔ کم‌تکرار و HBM تنگ مفید است؛ برای دادهٔ پرتکرار، stage بهتر است. روی سخت‌افزار فعلی نیاز به مسیر مستقیم دارد. |
| **می‌شود CXL→cache بدون HBM؟** | روی سخت‌افزار فعلی نه؛ L2 مقصد DMA نیست و CXL.mem توسط host مدیریت می‌شود. یک جهت تحقیقاتی است: CXL→L2، memory-side cache، و sector-level fetch. NetCrafter و Snake برای این مسیر relevant هستند. |
| **سه مقاله چطور ترکیب می‌شوند؟** | CXL-CCL لایهٔ collective و synchronization است. Snake پیش‌واکشی داخل GPU است. NetCrafter مدیریت و اولویت‌بندی ترافیک شبکه است. لایهٔ گمشده، **سیاست جای‌گذاری CXL/HBM** است؛ کاری که ما شروع کردیم. |

---

## ۳) چه چیزی پیاده کردیم (۴ دقیقه)

### الف) مدل HBM و tiering

قبلاً فقط یک staging budget داشتیم. حالا داریم:

- `hbm_bytes`: ظرفیت HBM هر rank؛
- چهار سیاست:
  - `stage`: همیشه کپی به HBM (رفتار مقاله)؛
  - `direct`: هیچ HBM نمی‌گیرد؛ هر access از CXL؛
  - `reuse`: کم‌تکرارها direct، پرتکرارها stage؛
  - `promote`: اول direct، بعد از threshold به HBM promote می‌کند.
- متریک‌ها: HBM peak/mean، direct/staged access، promotion، capacity fallback.
- همهٔ سیاست‌ها payload یکسان تولید می‌کنند و verify می‌شوند.

### ب) ReduceScatter

- هر rank یک shard از output را owns می‌کند.
- local contribution را در accumulator می‌گذارد.
- remote contributionها را بعد از stage شدن reduce می‌کند.
- verification فعلاً byte-wise XOR است، نه floating-point.
- direct/reuse/promote رد می‌شوند، چون near-memory reduction نداریم.
- متریک‌ها: `reduced_chunks` و `reduction_contributions`.

### ج) اندازه‌گیری واقعی reuse

- فلگ `-trace-mem` را که قبلاً بی‌استفاده بود وصل کردیم.
- در emulation storage accessor، accessهای ترجمه‌شده را می‌شماریم.
- خروجی: reuse هر chunk بر اساس خط ۶۴ بایتی.
- دو benchmark واقعی اجرا شد:
  - **VectorAdd 256×256**: reuse ≈ ۱۶؛
  - **PolyBench GEMM 64×64**: reuse ≈ ۶۴.

---

## ۴) نتایج (۵ دقیقه)

### الف) مدل synthetic

| حالت | سیاست | زمان | نسبت به stage | HBM |
|---|---|---|---:|---:|
| reuse=1 | stage | 19,768ns | 1.00× | 24,576B |
| reuse=1 | direct/reuse/promote | 19,768ns | 1.00× | **0B** |
| reuse=8 | stage | 131,768ns | 1.00× | 32,768B |
| reuse=8 | direct | 245,684ns | 1.86× کندتر | 0B |
| reuse=8 + HBM تنگ | stage | 209,508ns | 1.00× | 32,768B |
| reuse=8 + HBM تنگ | **promote** | **165,032ns** | **0.79×** | **8,192B** |

**پیام:**

- **دادهٔ یک‌بارمصرف:** روش `direct` مصرف HBM را کم می‌کند، ولی زمان را تقریباً بهتر نمی‌کند.
- **دادهٔ پرتکرار:** روش `stage` بهتر است.
- **HBM تنگ:** روش `promote` حدود ۲۱٪ بهتر از `stage` است.

### ب) benchmark واقعی

| Benchmark | reuse | stage (HBM تنگ) | promote (HBM تنگ) | بهبود |
|---|---:|---:|---:|---:|
| VectorAdd 256×256 | ≈۱۶ | 453,554ns | **298,572ns** | **۳۴.۲٪** |
| PolyBench GEMM 64×64 | ≈۶۴ | 1,389,106ns | **860,572ns** | **۳۸.۰٪** |

در حالت roomy، direct در VectorAdd حدود ۱.۹۴× و در GEMM حدود ۱.۹۹× کندتر از stage است؛ یعنی برای دادهٔ پرتکرار، direct گزینهٔ خوبی نیست.

### ج) ReduceScatter

| Ranks | Chunks | Workload | زمان | Remote contribution |
|---:|---:|---|---:|---:|
| 3 | 8 | AllGather | 19,768ns | 48 |
| 3 | 8 | ReduceScatter | 13,503ns | 16 |
| 6 | 8 | AllGather | 56,629ns | 240 |
| 6 | 8 | **ReduceScatter** | **23,525ns** | **40** |

ReduceScatter فقط shard خودش را می‌خواند؛ در ۶ rank، ۴۰ contribution در برابر ۲۴۰.

---

## ۵) محدودیت‌ها (۳ دقیقه)

- نتایج **مدل معماری** هستند، نه اندازه‌گیری روی CXL hardware.
- `direct` فرض می‌کند GPU می‌تواند مستقیم از CXL بخواند؛ GPUهای فعلی معمولاً نمی‌توانند.
- profiler روی **emulation** است، نه مدل کامل CU/L1/L2 timing.
- ReduceScatter فعلاً XOR است، نه floating-point.
- HBM eviction و page migration را مدل نکردیم.
- threshold به workload وابسته است؛ عدد ثابت جهانی نیست.

---

## ۶) قدم بعدی و تصمیم‌ها (۲ دقیقه)

سه گزینه داریم:

۱. **Near-memory reduction** برای ReduceScatter؛  
۲. **CXL→L2 + sector fetch** و ترکیب با Snake/NetCrafter؛  
۳. **اتصال به مدل کامل CU/L1/L2** و کالیبراسیون با سخت‌افزار.

پیشنهاد من:

> اول near-memory reduction و کامل کردن ReduceScatter، بعد CXL→L2؛ کالیبراسیون را موازی شروع کنیم.

سه سؤالی که از شما دارم:

- برای paper بعدی، کدام مسیر اولویت دارد؟
- آیا نتیجهٔ مدل + trace واقعی برای این مرحله کافی است، یا حتماً اندازه‌گیری سخت‌افزاری لازم است؟
- target venue و timeline چیست؟

---

## ۷) جملات کلیدی برای گفتن

- «مقاله همیشه داده را در HBM می‌گذارد؛ سؤال ما این بود که آیا این کار برای همهٔ داده‌ها لازم است.»
- «ما چهار سیاست اضافه کردیم و با benchmark واقعی نشان دادیم reuse بالا باید stage شود.»
- «زیر فشار HBM، promotion حدود ۲۱٪ در مدل و ۳۴–۳۸٪ در benchmark واقعی بهتر است.»
- «ReduceScatter را هم اضافه کردیم، ولی چون reduction نیاز به compute دارد، فعلاً stage اجباری است.»
- «نوآوری اصلی، زیر سؤال بردن stage همیشگی و اتصال semantics collective به tiering است.»

---

## ۸) اگر سؤال سخت پرسید

| سؤال | جواب |
|---|---|
| «این واقعی است؟» | traceها واقعی‌اند، ولی CXL hardware نیست؛ مدل معماری است و باید کالیبره شود. |
| «چرا direct همیشه بهتر نیست؟» | چون CXL کندتر از HBM است؛ direct فقط برای reuse کم یا HBM تنگ معنی دارد. |
| «چرا ReduceScatter سخت است؟» | reduction باید روی دادهٔ staged یا near-memory انجام شود؛ direct بدون reduction unit کار نمی‌کند. |
| «نوآوری چیست؟» | زیر سؤال بردن stage همیشگی، سیاست reuse-aware، trace واقعی، و مسیر ReduceScatter. |
| «چه چیزی کم است؟» | کالیبراسیون سخت‌افزار، مدل کامل حافظه، و near-memory reduction. |

---

## جمع‌بندی یک‌خطی

> CXL-CCL همیشه داده را در HBM می‌گذارد؛ ما نشان دادیم برای دادهٔ یک‌بارمصرف این کار لازم نیست، برای دادهٔ پرتکرار لازم است، و زیر فشار HBM می‌شود با یک سیاست promotion بهتر عمل کرد.
