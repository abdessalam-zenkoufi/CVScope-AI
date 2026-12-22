import html
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# ==============================================================================
# 1. خريطة الدمج الدلالي للفئات (من 30+ فئة خام إلى 11 عائلة وظيفية متوازنة)
# ==============================================================================
CATEGORY_MAP = {
    # دمج العائلات التقنية الأربع في فئة واحدة موحّدة (11 عائلة وظيفية)
    "Software Developer": "IT & Tech",
    "Web Developer": "IT & Tech",
    "Python Developer": "IT & Tech",
    "Java Developer": "IT & Tech",
    "Systems Administrator": "IT & Tech",
    "Network Administrator": "IT & Tech",
    "Security Analyst": "IT & Tech",
    "Database Administrator": "IT & Tech",
    "Project Manager": "IT & Tech",
    "Information Technology": "IT & Tech",

    # العائلات غير التقنية المدمجة دلالياً
    "Accountant": "Finance, Accounting & Banking",
    "Finance": "Finance, Accounting & Banking",
    "Banking": "Finance, Accounting & Banking",

    "Sales": "Sales & Business Development",
    "Business Development": "Sales & Business Development",

    "Designer": "Creative, Design & Media",
    "Arts": "Creative, Design & Media",
    "Digital Media": "Creative, Design & Media",
    "Apparel": "Creative, Design & Media",

    "Engineering": "Engineering & Construction",
    "Construction": "Engineering & Construction",

    "Healthcare": "Healthcare & Wellness",
    "Fitness": "Healthcare & Wellness",

    "Hr": "Corporate, HR & Consulting",
    "Consultant": "Corporate, HR & Consulting",
    "Public Relations": "Corporate, HR & Consulting",
}

TECH_FAMILIES = {
    "Software & Web Development",
    "IT Infrastructure & Security",
    "Data & Database",
    "IT Project Management",
}
TECH_SUPER_LABEL = "IT & Tech"

# ==============================================================================
# 2. قائمة كلمات مفتاحية متوازنة (تقنية + تجارية ومبيعات + تخصصات أخرى)
#    تُستخدم فقط في حساب الكثافة للانحدار والترتيب، وليس في التصنيف
# ==============================================================================
DOMAIN_KEYWORDS = {
    # تقنية وبرمجة
    "python", "java", "sql", "javascript", "html", "css", "react", "angular",
    "node", "aws", "azure", "docker", "kubernetes", "linux", "windows", "server",
    "network", "security", "firewall", "database", "oracle", "mysql", "mongodb",
    "git", "agile", "scrum", "data", "machine", "learning", "cloud", "api", "rest",
    "testing", "qa", "sap", "erp", "architecture", "support", "troubleshooting",
    "nextjs", "typescript", "postgresql", "supabase", "redis", "nginx", "pytorch",
    "vitest", "tensorflow", "pandas", "numpy", "scikit", "flask", "django",
    "fastapi", "graphql",

    # مبيعات وتطوير أعمال وتجارة
    "sales", "sale", "retail", "customer", "crm", "negotiation", "revenue",
    "quota", "target", "prospect", "client", "lead", "pipeline", "account",
    "b2b", "b2c", "merchandise", "checkout", "pos", "ecommerce", "commerce",
    "marketing", "branding", "promotion", "store", "conversion", "upselling",

    # مالية ومحاسبة وموارد بشرية وإدارة
    "accounting", "finance", "audit", "tax", "budget", "forecast", "invoice",
    "payroll", "excel", "hr", "recruitment", "onboarding", "talent", "training",
    "management", "project", "analysis", "consulting", "strategy", "communication",
    "engineering", "design", "cad", "construction", "safety", "healthcare",
    "patient", "clinical", "fitness", "coaching", "teaching", "curriculum",
    "legal", "contract", "aviation", "culinary", "kitchen",
}

# ==============================================================================
# 3. أنماط التعابير النمطية (Regex) لإخفاء الهوية وتنظيف HTML واستخراج الخبرة
# ==============================================================================
EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b")
PHONE_PATTERN = re.compile(r"(\+?\d{1,3}[-.\s]?)?(\(?\d{3}\)?[-.\s]?)?\d{3}[-.\s]?\d{4}")
URL_PATTERN = re.compile(r"http\S+|www\.\S+|linkedin\.com/\S+|github\.com/\S+")
DEMOGRAPHIC_PATTERN = re.compile(
    r"\b(male|female|man|woman|mr|mrs|ms|miss|gender|sex|age|dob|date of birth|"
    r"married|single|divorced|nationality|citizen|visa|religion|race|ethnicity)\b",
    re.IGNORECASE,
)

HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
LSPAN_PATTERN = re.compile(r"l([a-z]{2,25})span", re.IGNORECASE)
STANDALONE_SPAN_PATTERN = re.compile(r"\b(span|div|br|nbsp|amp|quot|lt|gt)\b", re.IGNORECASE)

EXP_PATTERN = re.compile(
    r"(?<![\d.])(\d{1,2}(?:\.\d+)?)\+?\s*(?:years?|yrs?)\s*(?:of\s+)?(?:experience|exp)?",
    re.IGNORECASE,
)
_MONTH_MAP = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6,
    "jul": 7, "july": 7, "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}
_DATE_TOKEN = r"(?:(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s*\.?\s*)?(?:\d{1,2}\s*/\s*)?(?:19|20)\d{2}"
DATE_RANGE_PATTERN = re.compile(
    rf"\b({_DATE_TOKEN})\s*(?:-|–|—|to)\s*({_DATE_TOKEN}|present|current)\b",
    re.IGNORECASE,
)

_STOP_WORDS = set(stopwords.words("english"))
_LEMMATIZER = WordNetLemmatizer()


# ==============================================================================
# 4. الدوال المشتركة
# ==============================================================================
def extract_category(text: str) -> str:
    """استخراج المسمى الوظيفي من جملة instruction وتوحيده."""
    match = re.search(r"for\s+(?:a|an)\s+(.*?)\s+Job", str(text), re.IGNORECASE)
    if match:
        return match.group(1).strip().title()
    return str(text).strip().title()


def clean_html_artifacts(text: str) -> str:
    """إزالة وسوم وبقايا HTML مثل l...span."""
    text = html.unescape(str(text))
    text = HTML_TAG_PATTERN.sub(" ", text)
    text = LSPAN_PATTERN.sub(r" \1 ", text)
    text = STANDALONE_SPAN_PATTERN.sub(" ", text)
    return text


def anonymize_and_tokenize(text: str):
    """إخفاء البيانات الشخصية والديموغرافية ثم التنظيف وLemmatization."""
    text = clean_html_artifacts(text)

    # إخفاء الهوية (إيميلات، هواتف، روابط، مؤشرات ديموغرافية)
    text = EMAIL_PATTERN.sub(" ", text)
    text = PHONE_PATTERN.sub(" ", text)
    text = URL_PATTERN.sub(" ", text)
    text = DEMOGRAPHIC_PATTERN.sub(" ", text)

    # إزالة الرموز والأرقام والإبقاء على الحروف فقط
    text_alpha = re.sub(r"[^a-z\s]", " ", text.lower())
    tokens = [
        _LEMMATIZER.lemmatize(word)
        for word in text_alpha.split()
        if word not in _STOP_WORDS and len(word) > 1
    ]
    return " ".join(tokens), tokens


def anonymize_and_clean(text: str) -> str:
    """نسخة مختصرة تعيد النص المنظف فقط."""
    cleaned_text, _ = anonymize_and_tokenize(text)
    return cleaned_text


def _parse_date_to_months(token: str, current_year: int = 2026, current_month: int = 12):
    t = token.strip().lower()
    if t in ("present", "current"):
        return current_year * 12 + current_month
    y_match = re.search(r"(19\d{2}|20\d{2})", t)
    if not y_match:
        return None
    year = int(y_match.group(1))
    month = 1
    m_num = re.search(r"(\d{1,2})\s*/\s*(?:19|20)\d{2}", t)
    if m_num and 1 <= int(m_num.group(1)) <= 12:
        month = int(m_num.group(1))
    else:
        for k, v in _MONTH_MAP.items():
            if re.search(rf"\b{k}\b", t):
                month = v
                break
    return year * 12 + month


def extract_years_experience(text: str, current_year: int = 2026) -> float:
    """استخراج سنوات الخبرة سواء ذُكرت صراحةً أو عبر نطاقات التواريخ مع دمج الفترات المتداخلة."""
    s = str(text)
    explicit = [float(m) for m in EXP_PATTERN.findall(s) if 0 < float(m) <= 45]
    if explicit:
        return float(max(explicit))

    intervals = []
    max_m = current_year * 12 + 12
    min_m = 1975 * 12 + 1
    for start, end in DATE_RANGE_PATTERN.findall(s):
        m1 = _parse_date_to_months(start, current_year)
        m2 = _parse_date_to_months(end, current_year)
        if m1 is not None and m2 is not None and min_m <= m1 <= m2 <= max_m:
            intervals.append((m1, m2))

    if intervals:
        intervals.sort()
        merged = [intervals[0]]
        for s_m, e_m in intervals[1:]:
            prev_s, prev_e = merged[-1]
            if s_m <= prev_e:
                merged[-1] = (prev_s, max(prev_e, e_m))
            else:
                merged.append((s_m, e_m))
        total_months = sum(e_m - s_m for s_m, e_m in merged)
        return round(min(total_months / 12.0, 45.0), 1)

    return 0.0


def compute_skill_density(cleaned_text: str) -> float:
    """حساب كثافة الكلمات المفتاحية المهنية في النص المنظف."""
    tokens = str(cleaned_text).split()
    if not tokens:
        return 0.0
    hits = sum(1 for t in tokens if t in DOMAIN_KEYWORDS)
    return hits / len(tokens)
