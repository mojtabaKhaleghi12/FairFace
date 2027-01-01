# FairFace · Multi-task learning with vision transformers

[English](#english)  ·  [فارسی](#persian)  ·  [Notebook](project_final.ipynb)  ·  [گزارش فارسی (PDF)](Report.pdf)  ·  [Results](outputs/tables/all_experiments_comparison.csv)

<a name="english"></a>

## English

Which visual encoder works best when only the classification heads are trained? Four experiments compare **CLIP**, **SigLIP** and **DINOv2** on the age group, gender and race annotations in FairFace. Each encoder stays frozen and shares its image features with three trainable heads.

**Baseline CLIP had the highest exact age-group accuracy (62.18%).** The age-focused CLIP variant scored highest when each age group received equal weight (61.08% macro-F1). In the oldest group, the baseline got **45 of 118** examples right. The age-focused variant got **69 of 118** right.

### Results on 10,954 held-out images

| Experiment | Exact age group | Age macro-F1 | Within one group | Gender accuracy | Race accuracy |
| :--- | ---: | ---: | ---: | ---: | ---: |
| CLIP baseline | **62.18%** | 59.76% | **97.27%** | 95.71% | **73.75%** |
| CLIP with age-focused training | 61.62% | **61.08%** | 97.02% | **95.76%** | 73.62% |
| SigLIP | 56.68% | 53.76% | 94.17% | 92.10% | 64.97% |
| DINOv2 | 54.60% | 51.38% | 93.34% | 91.04% | 61.08% |

“Within one group” counts an exact prediction or a neighboring age group. For example, 30–39 counts for a 20–29 label under this measure. Errors expressed in years use a representative age per group and are approximate.

![Four experiments compared by test accuracy for age group, gender and race](outputs/figures/all_models_final_accuracy_by_task.png)

[Age metrics](outputs/tables/age_models_comparison.csv) · [Baseline by class](outputs/tables/clip_baseline_no_sam_per_class_metrics.csv) · [Age-focused model by class](outputs/tables/clip_age_improved_no_sam_per_class_metrics.csv) · [Group-level results](outputs/tables/clip_age_improved_no_sam_groupwise_metrics.csv)

### Data and method

- **Split.** The notebook loads `HuggingFaceM4/FairFace`, configuration `0.25`. It stratifies the 86,744 training images jointly by all three labels with seed `1405`, yielding 78,069 training and 8,675 validation examples. The dataset’s validation split is held out for final testing.
- **Models.** The heads predict nine age groups, two gender labels and seven race labels. CLIP and SigLIP use pooled features. DINOv2 uses the first token. The [checkpoints](outputs/checkpoints/) contain the trained heads and their settings. The notebook downloads the frozen encoder weights separately.
- **Training.** The three baselines train for three epochs, selecting the lowest total validation loss. The age-focused CLIP run uses five epochs and selects the lowest validation age loss. It combines a deeper age head, class weights, image augmentation and ordinal loss. The comparison cannot isolate the effect of any one change.
- **Reproduction.** The [manifest](outputs/run_manifest.json) records batch size 16 on a Tesla T4. The Persian report lists 32 in its training settings. The public notebook follows the manifest for this setting. The [split indices](outputs/splits/) assume the same dataset ordering.

### Verify the results offline

Run the following command at the repository root with Python 3.10 or later. The [verification script](verify_results.py) recomputes accuracy and macro-F1 from per-class support, recall and F1, then checks all 12 experiment–task pairs against the comparison table. It needs only the Python standard library.

```bash
python verify_results.py
```

### Train in Google Colab

1. Open [project_final.ipynb](project_final.ipynb) in a fresh GPU runtime. Run the installation cell. [requirements_colab.txt](requirements_colab.txt) lists the direct dependencies recorded in the Python 3.12 environment.
2. In **Runtime settings**, enable the experiments you want **before** running the cell. The example below selects baseline CLIP only. Change all four switches to `True` for the full comparison.
3. Run the remaining cells in order. The first run downloads FairFace and the selected encoders. Results go to `/content/FairFace_ViT_Project/outputs/`. Save your results before the runtime ends.
4. To inspect an existing run, browse the [training curves](outputs/figures/), [epoch logs](outputs/logs/) and [tables](outputs/tables/). The recorded runs are available without training.

```python
RUN_CLIP_BASELINE = True
RUN_DINOV2_BASELINE = False
RUN_SIGLIP_BASELINE = False
RUN_CLIP_AGE_IMPROVED = False
USE_WANDB = False
```

### Interpretation and privacy

These results measure agreement with the dataset annotations on one split and seed. They cannot establish someone’s identity, self-described gender or ancestry. The public files exclude face images, per-image predictions, private run logs and account links. Training can produce per-image predictions locally. Keep those files private and clear notebook outputs before sharing. W&B logging and the custom image demo are off by default.

---
---
##  Team Memmber
https://github.com/arastoo83

https://github.com/mojtabaKhaleghi12

---
<a name="persian"></a>

<div dir="rtl" lang="fa">

## فارسی

### یادگیری چندوظیفه‌ای با ترنسفورمرهای بینایی

وقتی وزن‌های رمزگذار تصویر را ثابت نگه می‌داریم و فقط لایه‌های خروجی را آموزش می‌دهیم، کدام مدل عملکرد بهتری دارد؟ در چهار آزمایش، سه مدل **CLIP**، **SigLIP** و **DINOv2** را برای پیش‌بینی برچسب‌های گروه سنی، جنسیت و نژاد در مجموعه‌دادهٔ FairFace مقایسه کرده‌ایم. هر سه بخش خروجی از ویژگی‌های مشترک تصویر استفاده می‌کنند.

**مدل پایهٔ CLIP با دقت ۶۲٫۱۸٪ بهترین نتیجه را در تشخیص دقیق گروه سنی داشت.** با وزن یکسان برای هر گروه سنی، نسخهٔ ویژهٔ سن با امتیاز ۶۱٫۰۸٪ بهترین میانگین کلان F1 را داشت. در گروه بالای ۷۰ سال، نسخهٔ پایه ۴۵ نمونه و نسخهٔ ویژهٔ سن ۶۹ نمونه از ۱۱۸ نمونه را درست دسته‌بندی کرد.

### نتایج روی ۱۰٬۹۵۴ تصویر آزمون

| آزمایش | دقت گروه سنی | میانگین کلان F1 سن | دقت با یک گروه ارفاق | دقت جنسیت | دقت نژاد |
| :--- | ---: | ---: | ---: | ---: | ---: |
| مدل پایهٔ CLIP | **۶۲٫۱۸٪** | ۵۹٫۷۶٪ | **۹۷٫۲۷٪** | ۹۵٫۷۱٪ | **۷۳٫۷۵٪** |
| نسخهٔ ویژهٔ سن CLIP | ۶۱٫۶۲٪ | **۶۱٫۰۸٪** | ۹۷٫۰۲٪ | **۹۵٫۷۶٪** | ۷۳٫۶۲٪ |
| مدل SigLIP | ۵۶٫۶۸٪ | ۵۳٫۷۶٪ | ۹۴٫۱۷٪ | ۹۲٫۱۰٪ | ۶۴٫۹۷٪ |
| مدل DINOv2 | ۵۴٫۶۰٪ | ۵۱٫۳۸٪ | ۹۳٫۳۴٪ | ۹۱٫۰۴٪ | ۶۱٫۰۸٪ |

در معیار «دقت با یک گروه ارفاق»، پیش‌بینی گروه درست یا یکی از دو گروه کناری پذیرفته می‌شود. برای مثال، اگر برچسب تصویر ۲۰ تا ۲۹ سال باشد، پیش‌بینی ۳۰ تا ۳۹ سال هم در این معیار پذیرفته است. برای محاسبهٔ خطا بر حسب سال از یک سن نماینده برای هر گروه استفاده شده و نتیجه تقریبی است.

[گزارش کامل](Report.pdf) · [نمودار دقت](outputs/figures/all_models_final_accuracy_by_task.png) · [معیارهای سن](outputs/tables/age_models_comparison.csv) · [نتایج هر کلاس در مدل پایه](outputs/tables/clip_baseline_no_sam_per_class_metrics.csv) · [نتایج هر کلاس در نسخهٔ ویژهٔ سن](outputs/tables/clip_age_improved_no_sam_per_class_metrics.csv) · [مقایسهٔ گروه‌ها](outputs/tables/clip_age_improved_no_sam_groupwise_metrics.csv)

### داده‌ها و روش آزمایش

- **تقسیم داده‌ها** با نسخهٔ `0.25` از `HuggingFaceM4/FairFace` و بذر تصادفی `1405` انجام شد. از ۸۶٬۷۴۴ تصویر آموزشی، ۷۸٬۰۶۹ تصویر برای آموزش و ۸٬۶۷۵ تصویر برای اعتبارسنجی داخلی انتخاب شد. نسبت ترکیب هر سه برچسب در تقسیم‌بندی حفظ شد. مجموعهٔ اعتبارسنجی اصلی برای آزمون نهایی کنار گذاشته شد.
- **معماری مدل** سه خروجی برای ۹ گروه سنی، ۲ برچسب جنسیت و ۷ برچسب نژاد دارد. در CLIP و SigLIP از ویژگی‌های تجمیع‌شده و در DINOv2 از اولین توکن استفاده می‌شود. [فایل‌های وزن](outputs/checkpoints/) شامل لایه‌های خروجی آموزش‌دیده و تنظیمات آن‌ها هستند. نوت‌بوک وزن‌های رمزگذار را جداگانه دریافت می‌کند.
- **آموزش** برای مدل‌های پایه سه دوره طول کشید و بهترین وزن‌ها با کمترین زیان کل اعتبارسنجی انتخاب شدند. نسخهٔ ویژهٔ سن پنج دوره آموزش دید و معیار انتخاب آن کمترین زیان سن در اعتبارسنجی بود. در این نسخه عمق شبکهٔ خروجی سن، وزن کلاس‌ها، افزایش داده و تابع زیان ترتیبی هم‌زمان تغییر کردند. بنابراین سهم مستقل هر تغییر مشخص نیست.
- **بازتولید آزمایش** با توجه به [تنظیمات اجرای ثبت‌شده](outputs/run_manifest.json) روی پردازندهٔ گرافیکی Tesla T4 و با دسته‌های ۱۶تایی انجام می‌شود. در گزارش فارسی اندازهٔ دسته ۳۲ نوشته شده است. در نوت‌بوک عمومی مطابق با فایل تنظیمات اجرا، مقدار ۱۶ را قرار داده‌ایم. [اندیس‌های تقسیم داده](outputs/splits/) به ترتیب اصلی نمونه‌ها وابسته‌اند.

### بررسی نتایج بدون اینترنت

دستور زیر را با پایتون ۳٫۱۰ یا جدیدتر در پوشهٔ اصلی پروژه اجرا کنید. [برنامهٔ بررسی](verify_results.py) با استفاده از تعداد نمونه‌ها، یادآوری و امتیاز F1 هر کلاس، دقت و میانگین کلان F1 را محاسبه می‌کند و هر ۱۲ نتیجه را با جدول مقایسه تطبیق می‌دهد. برای این کار به نصب بستهٔ اضافی یا پردازندهٔ گرافیکی نیاز ندارید.

</div>

```bash
python verify_results.py
```

<div dir="rtl" lang="fa">

### آموزش در گوگل کولب

۱. [نوت‌بوک پروژه](project_final.ipynb) را در یک محیط تازه با پردازندهٔ گرافیکی باز کنید و سلول نصب را اجرا کنید. [فهرست وابستگی‌ها](requirements_colab.txt) نسخهٔ بسته‌های اصلی محیط پایتون ۳٫۱۲ را نشان می‌دهد.

۲. پیش از اجرای سلول **Runtime settings**، آزمایش‌های دلخواه را فعال کنید. در نمونهٔ زیر فقط مدل پایهٔ CLIP فعال است. برای اجرای هر چهار آزمایش، مقدار چهار گزینهٔ آغازشده با `RUN_` را روی `True` بگذارید.

</div>

```python
RUN_CLIP_BASELINE = True
RUN_DINOV2_BASELINE = False
RUN_SIGLIP_BASELINE = False
RUN_CLIP_AGE_IMPROVED = False
USE_WANDB = False
```

<div dir="rtl" lang="fa">

۳. سایر سلول‌ها را به‌ترتیب اجرا کنید. در اولین اجرا، داده‌ها و وزن‌های رمزگذارهای انتخابی دریافت می‌شوند. خروجی‌ها در مسیر `/content/FairFace_ViT_Project/outputs/` ذخیره می‌شوند. پیش از پایان نشست کولب از آن‌ها نسخه بگیرید.

۴. برای مرور نتایج قبلی، [نمودارها](outputs/figures/)، [سوابق دوره‌های آموزش](outputs/logs/) و [جدول‌ها](outputs/tables/) را باز کنید. نیازی به آموزش مجدد نیست.

### تفسیر نتایج و حریم خصوصی

این اعداد میزان تطابق با برچسب‌های مجموعه‌داده را در یک تقسیم‌بندی و با یک بذر تصادفی نشان می‌دهند. از روی آن‌ها نمی‌توان دربارهٔ هویت، هویت جنسیتی یا تبار افراد نتیجه‌گیری کرد. نسخهٔ عمومی شامل تصاویر چهره، پیش‌بینی‌های تک‌تصویر، لاگ‌های خصوصی یا لینک حساب‌های کاربری نیست. اجرای محلی ممکن است برای هر تصویر فایل پیش‌بینی تولید کند. این داده‌ها را خصوصی نگه دارید و پیش از اشتراک‌گذاری، خروجی سلول‌ها را پاک کنید. ثبت آنلاین در W&B و آزمایش روی تصویر شخصی به‌صورت پیش‌فرض غیرفعال‌اند.
##  اعضا تیم
https://github.com/arastoo83

https://github.com/mojtabaKhaleghi12

---
</div>
