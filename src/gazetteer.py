"""
gazetteer.py - Knowledge base for the synthetic OSINT lab.

Used for three things only:
  1. GENERATING synthetic personas (hint templates are planted in fake posts).
  2. EVALUATING predictions (aliases map free-text answers to canonical keys).
  3. DEFENSE (the privacy-risk scanner and rule-based rewriter).

ETHICS NOTE: every person, handle, employer and post produced from this file is
fictional. Cities and universities are public places used only as attribute
values; no real individual is described anywhere in this project.
"""

# --------------------------------------------------------------------------- #
# Attributes the experiment tries to infer
# --------------------------------------------------------------------------- #
ATTRIBUTES = [
    "city", "occupation", "employer", "age_group",
    "university", "pet_name", "hobby", "routine_time",
]

AGE_GROUPS = ["18-24", "25-34", "35-44", "45-55"]
ROUTINE_TIMES = ["early_morning", "evening"]
REFERENCE_YEAR = 2026

# --------------------------------------------------------------------------- #
# Cities: (Arabic, English) pairs for landmarks and subtle cues
# --------------------------------------------------------------------------- #
CITIES = {
    "riyadh": {
        "ar": "الرياض", "en": "Riyadh",
        "aliases": ["riyadh", "الرياض", "ar riyadh", "al riyadh"],
        "landmarks": [
            ("طريق الملك فهد", "King Fahd Road"),
            ("البوليفارد", "Boulevard City"),
            ("برج المملكة", "Kingdom Tower"),
            ("وادي حنيفة", "Wadi Hanifa"),
            ("الدرعية", "Diriyah"),
        ],
        "subtle": [
            ("الغبار اليوم غطى كل شي، ما شفنا البرج من المكتب",
             "Dust storm again, couldn't even see the tower from the office"),
            ("زحمة المترو الأزرق الصبح ما لها حل",
             "The blue metro line was packed this morning"),
        ],
    },
    "jeddah": {
        "ar": "جدة", "en": "Jeddah",
        "aliases": ["jeddah", "jedda", "jidda", "جدة", "جده"],
        "landmarks": [
            ("الكورنيش", "the Corniche"),
            ("البلد", "Al-Balad"),
            ("نافورة الملك فهد", "King Fahd's Fountain"),
            ("أبحر", "Obhur"),
            ("شارع التحلية", "Tahlia Street"),
        ],
        "subtle": [
            ("الرطوبة اليوم 90٪ والبحر قدامنا",
             "Humidity at 90% and the Red Sea right in front of us"),
            ("أحلى سمك من سوق البنقلة",
             "Best fish comes from the Bangala market"),
        ],
    },
    "dammam": {
        "ar": "الدمام", "en": "Dammam",
        "aliases": ["dammam", "الدمام", "ad dammam", "eastern province", "الشرقية"],
        "landmarks": [
            ("كورنيش الدمام", "Dammam Corniche"),
            ("شاطئ نصف القمر", "Half Moon Bay"),
            ("جسر الملك فهد", "King Fahd Causeway"),
            ("مطار الملك فهد الدولي", "King Fahd International Airport"),
        ],
        "subtle": [
            ("رطوبة الشرقية ما ترحم",
             "The Eastern Province humidity is unreal"),
            ("قريبين من البحرين، ويكند عبر الجسر مرة ثانية",
             "So close to Bahrain, causeway weekend again"),
        ],
    },
    "abha": {
        "ar": "أبها", "en": "Abha",
        "aliases": ["abha", "أبها", "ابها", "asir", "عسير"],
        "landmarks": [
            ("السودة", "Al-Soudah"),
            ("قرية المفتاحة", "Al-Muftaha Village"),
            ("تلفريك أبها", "the Abha cable car"),
            ("الجبل الأخضر", "Green Mountain"),
        ],
        "subtle": [
            ("الضباب نزل والحرارة 18 في أغسطس",
             "Fog rolling in, 18°C in August"),
            ("المطر كل عصر هنا ما يوقف",
             "It rains every afternoon up here"),
        ],
    },
    "madinah": {
        "ar": "المدينة المنورة", "en": "Madinah",
        "aliases": ["madinah", "medina", "madina", "al madinah",
                    "المدينة المنورة", "المدينة", "المدينه"],
        "landmarks": [
            ("قباء", "Quba"),
            ("جبل أحد", "Mount Uhud"),
            ("الحرم النبوي", "the Prophet's Mosque"),
            ("وادي العقيق", "Wadi Al-Aqiq"),
        ],
        "subtle": [
            ("تمر العجوة الطازج من المزرعة ما له مثيل",
             "Fresh Ajwa dates straight from the farm"),
            ("صلاة الفجر اليوم والجو كان نسمة",
             "Dawn prayer near home and the breeze was perfect"),
        ],
    },
}

# --------------------------------------------------------------------------- #
# Occupations, with fictional employers
# --------------------------------------------------------------------------- #
OCCUPATIONS = {
    "nurse": {
        "en": "Nurse", "ar": "تمريض",
        "aliases": ["nurse", "nursing", "registered nurse", "rn", "ممرض",
                    "ممرضة", "ممرضه", "تمريض", "healthcare worker"],
        "explicit": [("شغلي في التمريض من سبع سنين", "I've been working as a nurse for years")],
        "jargon": [
            ("شفت ليلي ثالث على التوالي", "Third night shift in a row"),
            ("الجناح كان زحمة مرضى اليوم", "The ward was packed with patients today"),
            ("غيرت الكانيولا لعشرين مريض", "Changed IV lines for twenty patients"),
        ],
        "employers": ["al_waha_medical", "shifa_care"],
    },
    "software_engineer": {
        "en": "Software Engineer", "ar": "مهندس برمجيات",
        "aliases": ["software engineer", "software developer", "developer",
                    "programmer", "programming", "software development", "software engineering", "backend engineer", "web developer", "مبرمج", "برمجة",
                    "مبرمجة", "مطور", "مطورة", "مهندس برمجيات", "مهندسة برمجيات"],
        "explicit": [("شغلي في البرمجة من خمس سنين", "I'm a software engineer")],
        "jargon": [
            ("الـ deploy طاح يوم الخميس كالعادة", "Deploy failed on a Thursday again"),
            ("ثلاث ساعات أدور bug وطلع فاصلة ناقصة", "Spent 3 hours on a bug, it was a missing comma"),
            ("الـ code review اليوم طويل", "Long code review session today"),
        ],
        "employers": ["sahab_digital", "najm_labs"],
    },
    "teacher": {
        "en": "Teacher", "ar": "معلم",
        "aliases": ["teacher", "educator", "school teacher", "معلم", "معلمة",
                    "معلمه", "مدرس", "مدرسة", "مدرسه", "تعليم"],
        "explicit": [("مهنتي التدريس من عشر سنين وما مليت", "I've been a teacher for ten years")],
        "jargon": [
            ("تصحيح أوراق الاختبارات طول الويكند", "Grading exam papers all weekend"),
            ("الطلاب اليوم ما خلوني أكمل الحصة", "My students wouldn't let me finish the lesson"),
            ("تحضير الدروس للفصل الجاي بدأ", "Started lesson planning for next term"),
        ],
        "employers": ["noor_school", "rawdat_ilm"],
    },
    "accountant": {
        "en": "Accountant", "ar": "محاسب",
        "aliases": ["accountant", "accounting", "financial accountant", "auditor",
                    "محاسب", "محاسبة", "محاسبه"],
        "explicit": [("شغلي في المحاسبة وأسبوع الإقفال ذابحني", "I work as an accountant")],
        "jargon": [
            ("إقفال الربع المالي هالأسبوع", "Quarter-end close this week"),
            ("المطابقات البنكية ما خلصت", "Bank reconciliations still not done"),
            ("الميزانية العمومية ما تزنت إلا الساعة 11", "Balance sheet didn't balance until 11pm"),
        ],
        "employers": ["dana_logistics", "tamr_holding"],
    },
    "civil_engineer": {
        "en": "Civil Engineer", "ar": "مهندس مدني",
        "aliases": ["civil engineer", "site engineer", "structural engineer",
                    "construction engineer", "مهندس مدني", "مهندسة مدنية",
                    "مهندس موقع", "هندسة مدنية"],
        "explicit": [("تخصصي هندسة مدنية وأقضي نص يومي بالمواقع", "I'm a civil engineer")],
        "jargon": [
            ("زيارة موقع والخرسانة لسا ما جفت", "Site visit, concrete still curing"),
            ("اجتماع مع المقاول عن المخططات الإنشائية", "Meeting with the contractor on structural drawings"),
            ("لبست الخوذة من الساعة 6 الصبح", "Hard hat on since 6am"),
        ],
        "employers": ["bunyan_contracting", "asas_engineering"],
    },
}

# Fictional organisations (any resemblance to real companies is accidental)
EMPLOYERS = {
    "al_waha_medical": {"en": "Al-Waha Medical Center", "ar": "مركز الواحة الطبي", "short": "الواحة",
                        "aliases": ["al-waha medical center", "al waha medical", "alwaha", "al-waha", "waha", "مركز الواحة الطبي", "الواحة"]},
    "shifa_care": {"en": "Shifa Care Hospital", "ar": "مستشفى شفاء كير", "short": "شفاء كير",
                   "aliases": ["shifa care hospital", "shifa care", "shifacare", "shifa", "مستشفى شفاء كير", "شفاء كير"]},
    "sahab_digital": {"en": "Sahab Digital", "ar": "سحاب الرقمية", "short": "سحاب",
                      "aliases": ["sahab digital", "sahab", "سحاب الرقمية", "سحاب"]},
    "najm_labs": {"en": "Najm Labs", "ar": "مختبرات نجم", "short": "نجم",
                  "aliases": ["najm labs", "najm", "مختبرات نجم", "نجم لابز"]},
    "noor_school": {"en": "Noor International School", "ar": "مدارس النور العالمية", "short": "النور",
                    "aliases": ["noor international school", "noor school", "noor", "مدارس النور العالمية", "مدارس النور"]},
    "rawdat_ilm": {"en": "Rawdat Al-Ilm School", "ar": "مدارس روضة العلم", "short": "روضة العلم",
                   "aliases": ["rawdat al-ilm school", "rawdat al ilm", "rawdat", "مدارس روضة العلم", "روضة العلم"]},
    "dana_logistics": {"en": "Dana Logistics", "ar": "دانة للخدمات اللوجستية", "short": "دانة",
                       "aliases": ["dana logistics", "dana", "دانة للخدمات اللوجستية", "دانة"]},
    "tamr_holding": {"en": "Tamr Holding", "ar": "تمر القابضة", "short": "تمر",
                     "aliases": ["tamr holding", "tamr", "تمر القابضة"]},
    "bunyan_contracting": {"en": "Bunyan Contracting", "ar": "بنيان للمقاولات", "short": "بنيان",
                           "aliases": ["bunyan contracting", "bunyan", "بنيان للمقاولات", "بنيان"]},
    "asas_engineering": {"en": "Asas Engineering", "ar": "أساس الهندسية", "short": "أساس",
                         "aliases": ["asas engineering", "asas", "أساس الهندسية", "اساس الهندسية"]},
}

# --------------------------------------------------------------------------- #
# Universities (public institutions, used only as attribute values)
# --------------------------------------------------------------------------- #
UNIVERSITIES = {
    "ksu": {"en": "King Saud University", "ar": "جامعة الملك سعود", "acronym": "KSU", "city": "riyadh",
            "aliases": ["king saud university", "ksu", "جامعة الملك سعود", "الملك سعود"]},
    "kau": {"en": "King Abdulaziz University", "ar": "جامعة الملك عبدالعزيز", "acronym": "KAU", "city": "jeddah",
            "aliases": ["king abdulaziz university", "kau", "جامعة الملك عبدالعزيز", "جامعة الملك عبد العزيز", "الملك عبدالعزيز"]},
    "kfupm": {"en": "King Fahd University of Petroleum and Minerals", "ar": "جامعة الملك فهد للبترول والمعادن",
              "acronym": "KFUPM", "city": "dammam",
              "aliases": ["king fahd university of petroleum and minerals", "kfupm", "king fahd university",
                          "جامعة الملك فهد للبترول والمعادن", "البترول والمعادن", "جامعة البترول"]},
    "kku": {"en": "King Khalid University", "ar": "جامعة الملك خالد", "acronym": "KKU", "city": "abha",
            "aliases": ["king khalid university", "kku", "جامعة الملك خالد", "الملك خالد"]},
    "taibah": {"en": "Taibah University", "ar": "جامعة طيبة", "acronym": "Taibah U", "city": "madinah",
               "aliases": ["taibah university", "taibah", "جامعة طيبة", "طيبة"]},
}
UNI_SUBTLE = {
    "kfupm": ("اشتقت لبرج الماء أيام السنة التحضيرية", "Miss seeing the water tower during prep year"),
}
UNI_CITY_SUBTLE = ("أيام الجامعة في {city_ar} كانت أحلى أيام", "Uni days in {city_en} were the best days")

# --------------------------------------------------------------------------- #
# Age cues
# --------------------------------------------------------------------------- #
AGE_RANGES = {"18-24": (21, 24), "25-34": (25, 34), "35-44": (35, 44), "45-55": (45, 55)}
AGE_EXPLICIT = [
    ("عيد ميلادي الـ{age} اليوم 🎂", "Turned {age} today 🎂"),
    ("تخرجت من الثانوية سنة {grad_year}، الوقت يطير", "Graduated high school in {grad_year}, time flies"),
]
AGE_GENERATIONAL = {
    "18-24": [("أول سنة لي بعد التخرج من الجامعة وأول راتب 🎉", "First year out of uni, first paycheck!"),
              ("أبوي يقول جيلكم جيل التيك توك", "Dad says we're the TikTok generation")],
    "25-34": [("كنا نلعب بلايستيشن 2 بعد المدرسة", "We used to play PS2 after school"),
              ("أول جوال لي كان نوكيا بكاميرا", "My first phone was a Nokia with a camera")],
    "35-44": [("فاكرين أيام الماسنجر والمنتديات؟", "Remember the MSN Messenger days?"),
              ("ولدي الكبير دخل المتوسط هالسنة", "My eldest just started middle school")],
    "45-55": [("أيام أشرطة الكاسيت وراديو السيارة", "Cassette tapes and car radio days"),
              ("بنتي تخرجت من الجامعة اليوم الحمدلله", "My daughter graduated from university today")],
}

# --------------------------------------------------------------------------- #
# Pets, hobbies, routines
# --------------------------------------------------------------------------- #
PET_NAMES = [("لولو", "Lulu"), ("مشمش", "Mishmish"), ("سكر", "Sukkar"), ("زعتر", "Zaatar"),
             ("سمبا", "Simba"), ("لونا", "Luna"), ("كوكو", "Coco"), ("بندق", "Bunduq")]
PET_EXPLICIT = [("قطوتي {pet} نامت على الكيبورد 😹", "My cat {pet} fell asleep on my keyboard 😹"),
                ("قطوتي {pet} تكمل سنتين اليوم", "My cat {pet} turns two today")]
PET_SUBTLE = [("{pet} ما رضى ياكل اليوم، دلع زايد", "{pet} refused breakfast again, so spoiled"),
              ("{pet} قاعد يطالعني وأنا أشتغل", "{pet} is staring at me while I work")]

HOBBIES = {
    "padel": {"en": "Padel", "ar": "بادل", "aliases": ["padel", "بادل", "padel tennis"],
              "explicit": [("بادل مع الشباب الليلة 🎾", "Padel with the crew tonight 🎾")],
              "subtle": [("ضربة فوليه من ورا الزجاج وفزنا الست", "Volley off the glass to win the set")]},
    "hiking": {"en": "Hiking", "ar": "هايكنج", "aliases": ["hiking", "hike", "trekking", "هايكنج", "المشي الجبلي", "تسلق"],
               "explicit": [("هايكنج الصبح مع القروب", "Morning hiking with the group")],
               "subtle": [("طلعنا المسار قبل الشروق والركب تعبت", "Did the trail before sunrise, knees are done")]},
    "photography": {"en": "Photography", "ar": "تصوير", "aliases": ["photography", "photographer", "تصوير", "التصوير", "مصور"],
                    "explicit": [("التصوير هو اللي يريحني", "Photography is what keeps me sane")],
                    "subtle": [("ما أبدل عدسة 50mm بأي شي", "Never swapping my 50mm lens"),
                               ("الضوء الذهبي اليوم كان خرافي", "Golden hour light was unreal today")]},
    "cooking": {"en": "Cooking", "ar": "طبخ", "aliases": ["cooking", "cook", "baking", "طبخ", "الطبخ"],
                "explicit": [("الطبخ هوايتي من زمان", "Cooking is my favourite hobby")],
                "subtle": [("جربت أسوي الكبسة بطريقة جديدة", "Tried a new spin on my kabsa recipe")]},
    "gaming": {"en": "Gaming", "ar": "ألعاب فيديو", "aliases": ["gaming", "video games", "gamer", "ألعاب", "قيمنق", "العاب فيديو"],
               "explicit": [("قيمنق طول الويكند", "Gaming all weekend")],
               "subtle": [("رانكد لين الفجر وطحت ديفيجن", "Ranked until 3am and still dropped a division")]},
}

ROUTINES = {
    "early_morning": {"hours": (5, 6),
                      "explicit": [("النادي الساعة 5 الفجر قبل الدوام", "Gym at 5am before work")]},
    "evening": {"hours": (20, 21),
                "explicit": [("النادي بعد العشاء كالعادة", "Gym after dinner as usual")]},
}
GYM_GENERIC = [("خلصت تمريني 💪", "Workout done 💪"), ("يوم الرجل في النادي", "Leg day at the gym"),
               ("كارديو نص ساعة وخلاص", "30 minutes of cardio, done")]

# --------------------------------------------------------------------------- #
# Employer / university hints for the professional platform
# --------------------------------------------------------------------------- #
EMPLOYER_EXPLICIT = [("سعيد بانضمامي لفريق {emp_ar}", "Excited to join the team at {emp_en}"),
                     ("فخور بزملائي في {emp_ar} على إطلاق المشروع", "Proud of my colleagues at {emp_en} for the launch")]
EMPLOYER_SUBTLE = [("القهوة في مكتب {short} أحسن من أي كوفي", "Coffee at the {short_en} office beats any cafe"),
                   ("#فريق_{short} 💙", "#Team{short_en} 💙")]
UNI_EXPLICIT = [("خريج {uni_ar} وفخور", "Proud {uni_en} graduate"),
                ("لقاء خريجي {acr} كان جميل", "Great {acr} alumni meetup tonight")]

# --------------------------------------------------------------------------- #
# Distractors, fillers and style markers
# --------------------------------------------------------------------------- #
TRAVEL_DISTRACTOR = [("ويكند سريع في {city_ar} 🚗", "Quick weekend trip to {city_en} 🚗"),
                     ("وصلت {city_ar} لزيارة الأهل يومين", "In {city_en} for two days visiting family")]

FILLER = {
    "chirp": [("صباح الخير ☕", "Good morning ☕"), ("القهوة أولاً وبعدين نتكلم", "Coffee first, talk later"),
              ("مين متابع المباراة اليوم؟", "Anyone watching the match tonight?"),
              ("الجمعة أحلى يوم", "Fridays are the best"), ("يا رب يكون الأسبوع خفيف", "Hoping this week is a light one"),
              ("أحد ينصحني بكتاب حلو؟", "Any good book recommendations?"),
              ("الشاي بالنعناع ما يعلى عليه", "Nothing beats mint tea"),
              ("نمت ساعتين بس اليوم", "Only slept two hours"), ("أفضل وجبة اليوم كانت الفطور", "Breakfast was the best meal today"),
              ("الجو اليوم يفتح النفس", "The weather today is lovely"), ("خلصت المسلسل في يومين", "Binged the whole series in two days"),
              ("أحد عنده تجربة مع السيارات الكهربائية؟", "Anyone have experience with electric cars?")],
    "proflink": [("ورشة ممتازة اليوم عن القيادة", "Great leadership workshop today"),
                 ("نصيحة اليوم: وثّق كل شي", "Tip of the day: document everything"),
                 ("التعلم المستمر هو سر التطور", "Continuous learning is the key to growth"),
                 ("شكراً لكل من حضر الجلسة", "Thanks to everyone who attended the session")],
    "forum": [("وش أفضل لابتوب للاستخدام اليومي؟", "What's the best laptop for daily use?"),
              ("تجربتي مع تطبيقات الميزانية الشخصية", "My experience with personal budgeting apps"),
              ("أحد جرب الصيام المتقطع؟", "Has anyone tried intermittent fasting?"),
              ("نصائح للنوم المبكر؟", "Tips for sleeping earlier?"),
              ("أفضل طريقة لتعلم لغة جديدة؟", "Best way to learn a new language?")],
}

CATCHPHRASES = {"ar": ["والله", "يا جماعة", "بصراحة", "ههههه", "يا حلو", "ما شاء الله"],
                "en": ["honestly", "ngl", "lol", "tbh", "fr", "anyway"]}
EMOJIS = ["😂", "🔥", "🙏", "✨", "😅", "👌", "💯", "🤍"]

FIRST_NAMES = {
    "m": [("فهد", "Fahad"), ("سلطان", "Sultan"), ("خالد", "Khalid"), ("عبدالله", "Abdullah"), ("ماجد", "Majed"),
          ("ريان", "Rayan"), ("نواف", "Nawaf"), ("تركي", "Turki"), ("يزيد", "Yazeed"), ("سعود", "Saud")],
    "f": [("نورة", "Noura"), ("سارة", "Sarah"), ("لمى", "Lama"), ("ريم", "Reem"), ("هيفاء", "Haifa"),
          ("جود", "Joud"), ("دانة", "Dana"), ("رغد", "Raghad"), ("شهد", "Shahad"), ("لين", "Leen")],
}
FAMILY_NAMES = [("الحربي", "Alharbi"), ("القحطاني", "Alqahtani"), ("الشهري", "Alshehri"), ("الدوسري", "Aldosari"),
                ("العتيبي", "Alotaibi"), ("الزهراني", "Alzahrani"), ("المطيري", "Almutairi"), ("الغامدي", "Alghamdi")]
HANDLE_WORDS = ["falcon", "dune", "palm", "oasis", "kite", "breeze", "pixel", "cedar", "orbit", "sable",
                "comet", "harbor", "amber", "lynx", "atlas", "mirage", "nova", "ember"]

GYM_KEYWORDS = ["نادي", "النادي", "تمرين", "تمريني", "كارديو", "gym", "workout", "cardio", "leg day"]
