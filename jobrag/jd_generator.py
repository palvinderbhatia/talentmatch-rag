"""Write a realistic job description (JD) for a structured TalentMatch job, from templates.

TalentMatch jobs have an empty `description`. Real job posts are free text, written in
many styles, so this generator varies:
- wording: several phrasings for every sentence and heading,
- structure: section order, optional sections (pay, benefits, hiring process),
- format: heading style ("## About us", "About us:", "ABOUT US"), bullet markers, and
  about 15% of posts written as plain paragraphs with no headings at all.

Rules that keep the data trustworthy:
- Facts come only from the job row (skills, experience, cities, pay, notice period).
- Template text is skill-neutral: the only skills a JD names are the job's own.
  tests/test_jd_generator.py checks this with the skill matcher (jobrag/skill_matcher.py).
- Deterministic: the random generator is seeded from the job id, so reruns give the
  same text.
"""

from __future__ import annotations

import hashlib
import random

# ---------------------------------------------------------------- content banks

PRODUCT = {  # what the company builds, by industry
    "fintech": ["payments and lending products", "a digital payments app", "credit and wealth products for young Indians"],
    "bfsi": ["digital banking and insurance platforms", "core banking products for retail customers", "insurance and claims platforms"],
    "saas": ["a B2B SaaS platform for mid-size businesses", "workflow software used by sales and support teams", "cloud software for small businesses"],
    "software": ["enterprise software products", "developer productivity tools", "software for manufacturing and retail companies"],
    "it_services": ["digital transformation projects for global clients", "custom software for clients in banking, retail and healthcare", "large engineering programmes for Fortune 500 clients"],
    "ecommerce": ["an online marketplace", "a quick-commerce app that delivers groceries in minutes", "a fashion and lifestyle shopping platform"],
    "healthtech": ["a healthcare platform for patients and doctors", "online consultations and diagnostics booking", "software for hospitals and clinics"],
    "edtech": ["a learning platform for school and college students", "online courses for working professionals", "test preparation products"],
    "logistics": ["shipment tracking and delivery software", "a freight and fleet management platform", "last-mile delivery for e-commerce brands"],
    "gaming": ["mobile games played by millions", "casual and skill-based games", "a social gaming platform"],
    "media": ["a streaming and content platform", "a news and video app", "a digital publishing platform"],
    "telecom": ["telecom network and subscriber platforms", "billing and customer platforms for a mobile operator", "connectivity products for enterprises"],
}

PRODUCT_SHORT = {  # short form, used inside duty sentences
    "fintech": "our payments products", "bfsi": "our banking platforms", "saas": "our platform",
    "software": "our products", "it_services": "our client projects", "ecommerce": "our marketplace",
    "healthtech": "our healthcare platform", "edtech": "our learning platform",
    "logistics": "our delivery platform", "gaming": "our games", "media": "our streaming platform",
    "telecom": "our subscriber platforms",
}

SCALE = ["millions of users", "over 10 million customers", "thousands of businesses", "customers across India", "users in more than 20 countries"]

COMPANY_INTRO = {
    "startup": [
        "{name} is a {stage} startup building {product}. We are a small team that moves fast, and every engineer has real ownership.",
        "At {name}, we are building {product}. We are a {stage} startup backed by leading investors.",
        "{name} is a {stage} company on a mission to build {product} for {scale}.",
    ],
    "product": [
        "{name} builds {product}, used by {scale}.",
        "{name} is a product company. We build {product} and serve {scale}.",
        "Founded over a decade ago, {name} builds {product} and is profitable and growing.",
    ],
    "service": [
        "{name} is a technology services company that delivers {product}.",
        "{name} partners with enterprises in India, the US and Europe to deliver {product}.",
        "With delivery centres across India, {name} delivers {product}.",
    ],
    "mnc": [
        "{name} is a global company with {size} employees and a large engineering centre in India, building {product}.",
        "{name} is a multinational with offices in over 30 countries. Our India teams build {product}.",
    ],
    "gcc": [
        "{name} is the Global Capability Centre (GCC) in India of a Fortune 500 company. Teams here build {product} for customers worldwide.",
        "{name} is the India technology hub of a global enterprise. We own {product} end to end, not just support work.",
    ],
}
STAGE = ["seed-funded", "Series A", "Series B", "fast-growing", "well-funded"]

TEAM = {
    "backend": ["Platform", "Payments", "Core Services", "Orders", "Identity"],
    "frontend": ["Web", "Growth", "Customer Experience", "Design Systems"],
    "fullstack": ["Product Engineering", "Merchant", "Internal Tools", "Growth"],
    "mobile": ["Mobile", "Consumer App", "Apps"],
    "ml_engineer": ["Model Platform", "Recommendations", "Search and Ranking", "Applied AI"],
    "data_scientist": ["Data Science", "Risk", "Pricing", "Personalisation"],
    "data_analyst": ["Business Insights", "Growth Insights", "Finance Insights"],
    "data_engineer": ["Data Platform", "Data Engineering", "Analytics Infrastructure"],
    "devops_sre": ["Reliability", "Infrastructure", "Developer Productivity"],
    "cloud_platform": ["Cloud Platform", "Cloud Infrastructure", "Cloud Centre of Excellence"],
    "qa_sdet": ["Quality Engineering", "Release Engineering", "Release Quality"],
    "product_manager": ["Product", "Consumer Product", "Platform Product"],
    "security": ["Security", "Product Security", "Security Engineering"],
}

FIELD = {  # what the experience is "in"
    "backend": "backend development", "frontend": "front-end development",
    "fullstack": "full-stack development", "mobile": "mobile app development",
    "ml_engineer": "putting models into production", "data_scientist": "applied data science",
    "data_analyst": "analyst roles", "data_engineer": "data engineering",
    "devops_sre": "infrastructure or operations roles", "cloud_platform": "cloud infrastructure",
    "qa_sdet": "software quality roles", "product_manager": "product roles",
    "security": "security engineering",
}

RESPONSIBILITIES = {  # skill-neutral on purpose: no tool or technology names
    "backend": [
        "Design, build and own the services that power {product}.",
        "Write clean, well-tested code and review the code of your teammates.",
        "Improve the performance, reliability and scalability of existing systems.",
        "Work with product managers and designers to turn requirements into working features.",
        "Debug production issues and make sure they do not happen again.",
        "Design data models and the interfaces other teams build on.",
        "Write technical design documents and give feedback on those of your peers.",
        "Track latency, error rates and cost, and fix what moves the wrong way.",
    ],
    "frontend": [
        "Build fast, accessible and responsive user interfaces for {product}.",
        "Turn designs into clean, reusable components.",
        "Own page performance: load time, rendering speed and bundle size.",
        "Work closely with designers and backend engineers on new features.",
        "Improve our shared component library and front-end tooling.",
        "Write tests for the UI and keep regressions out of production.",
        "Make sure our pages work well on slow networks and low-end phones.",
    ],
    "fullstack": [
        "Own features end to end, from the database to the screen.",
        "Build user-facing pages and the services behind them for {product}.",
        "Write clean, well-tested code and review the code of your teammates.",
        "Work with product and design to scope, build and ship features quickly.",
        "Improve performance and reliability across the stack.",
        "Debug issues in production, wherever in the stack they come from.",
        "Help shape our engineering practices as the team grows.",
    ],
    "mobile": [
        "Build and ship features in our mobile apps, used by {scale}.",
        "Improve app start time, battery use and crash rate.",
        "Work with designers to build smooth, native-feeling interactions.",
        "Own releases to the app stores, including staged rollouts.",
        "Handle offline mode, push notifications and deep links.",
        "Write tests and keep the app stable across many device models.",
    ],
    "ml_engineer": [
        "Take models from prototype to production and keep them healthy.",
        "Build pipelines for training, evaluation and deployment of models.",
        "Monitor model quality in production and retrain when it drifts.",
        "Work with data scientists to turn research ideas into product features.",
        "Reduce inference latency and serving cost.",
        "Build tooling that helps the team run experiments faster.",
    ],
    "data_scientist": [
        "Analyse large datasets to understand what drives customer behaviour.",
        "Build predictive models for problems such as churn, fraud and pricing.",
        "Define metrics and success criteria with product teams.",
        "Explain your findings to business stakeholders in plain language.",
        "Work with engineers to put models into production.",
        "Measure the impact of product changes and recommend what to do next.",
    ],
    "data_analyst": [
        "Build and maintain reports for business and leadership teams.",
        "Dig into the numbers to explain why key metrics went up or down.",
        "Answer ad-hoc questions from product, sales and finance teams.",
        "Define and track the key business metrics for your area.",
        "Find data quality issues and work with engineering to fix them at the source.",
        "Turn analysis into clear recommendations and presentations.",
    ],
    "data_engineer": [
        "Build and run reliable batch and real-time data jobs.",
        "Design data models that make analysis simple and fast.",
        "Own data quality, freshness and lineage for your domain.",
        "Make data easy to find and use for analysts and data scientists.",
        "Speed up slow jobs and reduce compute cost.",
        "Work with source system owners to bring new data into the platform.",
    ],
    "devops_sre": [
        "Keep our production systems available, fast and secure.",
        "Automate infrastructure setup and application deployments.",
        "Own alerting and the runbooks the team follows when things break.",
        "Lead the response to outages and write blameless reviews afterwards.",
        "Improve build and release pipelines so teams can ship several times a day.",
        "Plan capacity and keep infrastructure spend under control.",
    ],
    "cloud_platform": [
        "Design and run our cloud platform and account structure.",
        "Build self-service tooling so product teams can provision what they need safely.",
        "Define standards for networking, identity and access.",
        "Drive cost savings and reliability improvements across environments.",
        "Move workloads from our data centres to the cloud.",
        "Review architecture proposals from product teams.",
    ],
    "qa_sdet": [
        "Own the test strategy for {product}.",
        "Build and maintain automated test suites that run on every change.",
        "Find, report and track defects until they are fixed.",
        "Work with developers to build quality in from the start.",
        "Run release checks and sign off on releases.",
        "Track quality metrics such as escaped defects and flaky tests.",
    ],
    "product_manager": [
        "Own the roadmap for your product area.",
        "Talk to customers regularly and turn their problems into clear requirements.",
        "Prioritise work with engineering and design leads.",
        "Define success metrics and track them after launch.",
        "Write clear product specs that the team can build from.",
        "Work with sales, marketing and support on launches.",
    ],
    "security": [
        "Run security reviews of new features and system designs.",
        "Find and fix vulnerabilities in our applications and infrastructure.",
        "Respond to security incidents and lead the follow-up.",
        "Build security guardrails into the way teams build and ship software.",
        "Help teams meet regulatory and audit requirements.",
        "Teach engineers secure coding practices.",
    ],
}

SENIORITY_SUMMARY = {
    "fresher": ["This is an entry-level role, a good fit for recent graduates who want to learn from experienced engineers.",
                "You will join a structured onboarding programme and learn on real projects from day one."],
    "junior": ["You will work on well-defined problems with support from senior engineers.",
               "This role suits someone early in their career who wants to grow fast."],
    "mid": ["You will own features end to end and work with little supervision.",
            "We expect you to take a problem from idea to production on your own."],
    "senior": ["You will own major parts of the system, lead technical design and mentor others.",
               "You will be a technical anchor for the team and set the bar for quality."],
    "lead": ["You will lead a team of {n} engineers, set technical direction and own delivery.",
             "You will manage and grow a team of {n}, while staying hands-on in design reviews."],
}
SENIORITY_DUTIES = {
    "fresher": ["Learn our codebase and ship your first change in your first month."],
    "junior": ["Ask questions early and learn from code reviews."],
    "mid": [],
    "senior": ["Mentor junior team members and help them grow.", "Lead large pieces of work that span several teams."],
    "lead": ["Hire, coach and grow your team.", "Plan delivery with partner teams and their leads.",
             "Set technical direction and make the hard trade-off calls."],
}

SKILL_LINE = [  # one requirement per skill; {y} only used when min_years is known
    "Strong hands-on experience with {s}",
    "Solid working knowledge of {s}",
    "Proficiency in {s}",
    "Experience building production systems with {s}",
    "Good understanding of {s}",
]
SKILL_LINE_YEARS = ["{y}+ years of hands-on experience with {s}", "At least {y} years working with {s}"]
NICE_LINE = ["Experience with {s}", "Exposure to {s}", "Familiarity with {s}", "Any hands-on work with {s}"]
SOFT = [
    "Clear written and spoken communication.",
    "A strong sense of ownership.",
    "Comfort working in a fast-paced environment.",
    "Curiosity and a willingness to learn.",
    "Ability to work with people across teams and time zones.",
]
EDUCATION = {
    "default": ["B.E./B.Tech or an equivalent degree in Computer Science or a related field.",
                "A degree in engineering or a related field, or equivalent practical experience."],
    "data_scientist": ["A degree in a quantitative field such as mathematics, economics or engineering."],
    "data_analyst": ["A degree in engineering, mathematics, economics or commerce."],
    "product_manager": ["An engineering degree is preferred; an MBA is a plus but not required."],
}

BENEFITS = [
    "Health insurance for you, your spouse, children and parents",
    "Flexible working hours",
    "A yearly learning budget for courses, books and conferences",
    "Employee stock options (ESOPs)",
    "Performance bonus",
    "Generous leave policy, including a winter break",
    "Home office setup allowance",
    "Free meals and snacks at the office",
    "Wellness programme and mental health support",
    "Relocation support",
]
HIRING_STEPS = [
    ["Online assessment", "Two technical interviews", "Hiring manager round", "HR discussion"],
    ["Recruiter call", "Technical interview", "Architecture discussion", "Culture fit conversation"],
    ["Take-home assignment", "Assignment review call", "Final interview with the team lead"],
]
EEO = [
    "{name} is an equal opportunity employer. We welcome applicants of every gender, background and ability.",
    "We are committed to building a diverse team and are an equal opportunity employer.",
]

HEADINGS = {
    "about_company": ["About {name}", "About us", "Who we are", "About the company"],
    "role_summary": ["About the role", "The role", "Role overview", "Job summary"],
    "responsibilities": ["What you'll do", "Key responsibilities", "Responsibilities", "Roles and responsibilities"],
    "requirements": ["What we're looking for", "Requirements", "Qualifications", "Who you are", "Desired candidate profile"],
    "nice_to_have": ["Nice to have", "Good to have", "Bonus points", "Preferred qualifications"],
    "work_details": ["Location and work mode", "Work details", "Job details", "Where you'll work"],
    "benefits": ["What we offer", "Perks and benefits", "Benefits", "Why join us"],
    "hiring_process": ["Hiring process", "Interview process", "How we hire"],
}

# ---------------------------------------------------------------- helpers


def _rng(job_id: str) -> random.Random:
    return random.Random(int(hashlib.sha256(job_id.encode()).hexdigest()[:16], 16))


def _join(items: list[str]) -> str:
    """"a", "a and b", "a, b and c"."""
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _heading(text: str, style: str) -> str:
    return {"markdown": f"## {text}", "colon": f"{text}:", "caps": text.upper(), "plain": text}[style]


def _city(c: str) -> str:
    return c.replace("_", " ").title()


# ---------------------------------------------------------------- sections


def _sections(job, company, skills: dict[str, list[tuple[str, float | None]]], r: random.Random) -> dict[str, list[str]]:
    """Build every section's content as a list of lines (paragraphs or bullet items).

    Returns {section_key: [line, ...]}; the layout step decides headings and bullets.
    """
    fam = job["role_family"]
    product = r.choice(PRODUCT.get(company["industry"], PRODUCT["software"]))
    fill = dict(name=company["name"], product=product, scale=r.choice(SCALE),
                product_short=PRODUCT_SHORT.get(company["industry"], "our products"),
                stage=r.choice(STAGE), size=company["size"], n=r.choice([4, 5, 6, 8]))
    out: dict[str, list[str]] = {}

    out["about_company"] = [r.choice(COMPANY_INTRO[company["company_type"]]).format(**fill)]

    summary = f"We are looking for a {job['title']} to join our {r.choice(TEAM[fam])} team. "
    summary += r.choice(SENIORITY_SUMMARY[job["seniority"]]).format(**fill)
    out["role_summary"] = [summary]

    duties = r.sample(RESPONSIBILITIES[fam], k=min(len(RESPONSIBILITIES[fam]), r.randint(4, 6)))
    duties += SENIORITY_DUTIES[job["seniority"]]
    out["responsibilities"] = [d.replace("{product}", "{product_short}").format(**fill) for d in duties]

    # Requirements: experience, then the job's required skills, then education and soft skills.
    reqs = []
    lo, hi = job["min_experience_years"], job["max_experience_years"]
    if job["seniority"] == "fresher":
        reqs.append("0-1 years of experience. Final-year students and recent graduates are welcome.")
    elif lo is not None:
        reqs.append(f"{lo:g}-{hi:g} years of experience in {FIELD[fam]}." if hi is not None
                    else f"{lo:g}+ years of experience in {FIELD[fam]}.")
    required = skills["required"]
    if r.random() < 0.3:  # all skills in one sentence, as many posts do
        reqs.append(f"Hands-on experience with {_join([s for s, _ in required])}.")
    else:
        phrasings = r.sample(SKILL_LINE, k=len(SKILL_LINE))  # cycle, so lines don't repeat
        for i, (s, years) in enumerate(required):
            if years:
                reqs.append(r.choice(SKILL_LINE_YEARS).format(s=s, y=f"{years:g}") + ".")
            else:
                reqs.append(phrasings[i % len(phrasings)].format(s=s) + ".")
    if r.random() < 0.6:
        reqs.append(r.choice(EDUCATION.get(fam, EDUCATION["default"])))
    reqs += r.sample(SOFT, k=r.randint(1, 2))
    out["requirements"] = reqs

    if skills["nice"]:
        nice_phr = r.sample(NICE_LINE, k=len(NICE_LINE))
        out["nice_to_have"] = [nice_phr[i % len(nice_phr)].format(s=s) + "." for i, (s, _) in enumerate(skills["nice"])]

    work = []
    cities = ", ".join(_city(c) for c in job["locations"])
    mode = job["work_mode"]
    if mode == "remote":
        work.append("Work mode: Remote (anywhere in India)." if not cities
                    else f"Work mode: Remote, with occasional travel to {cities}.")
    elif mode == "hybrid":
        work.append(f"Location: {cities or 'any of our offices'}. Hybrid, {r.choice([2, 3])} days a week in the office.")
    else:
        work.append(f"Location: {cities or 'our main office'}. Work from office, 5 days a week.")
    notice = job["max_notice_period"]
    if notice is not None:
        work.append("Immediate joiners preferred (notice period up to 15 days)." if notice <= 15
                    else f"Notice period: up to {notice:g} days.")
    if job["openings"] > 1:
        work.append(f"We are hiring for {job['openings']} positions.")
    out["work_details"] = work

    perks = []
    if job["min_ctc_lpa"] is not None and job["max_ctc_lpa"] is not None:
        perks.append(r.choice(["CTC: {a:g}-{b:g} LPA.", "Salary range: Rs {a:g}-{b:g} lakh per year.",
                               "Compensation: {a:g}-{b:g} LPA, depending on experience."])
                     .format(a=job["min_ctc_lpa"], b=job["max_ctc_lpa"]))
    elif r.random() < 0.5:
        perks.append("Competitive salary, based on experience.")
    pool = [b for b in BENEFITS if "ESOP" not in b or company["company_type"] in ("startup", "product")]
    perks += [b + "." for b in r.sample(pool, k=r.randint(2, 5))]
    out["benefits"] = perks

    if r.random() < 0.35:
        out["hiring_process"] = r.choice(HIRING_STEPS)
    if r.random() < (0.7 if company["company_type"] in ("mnc", "gcc") else 0.2):
        out["eeo"] = [r.choice(EEO).format(**fill)]
    return out


# ---------------------------------------------------------------- layout


def _layout_sections(sec: dict[str, list[str]], name: str, r: random.Random) -> str:
    """Lay sections out under headings, with a style picked per JD."""
    style = r.choice(["markdown", "colon", "caps", "plain"])
    bullet = r.choice(["- ", "• ", "* ", "numbered"])
    order = ["about_company", "role_summary"] if r.random() < 0.6 else ["role_summary", "about_company"]
    order += ["responsibilities", "requirements", "nice_to_have"]
    tail = ["work_details", "benefits"]
    r.shuffle(tail)
    order += tail + ["hiring_process"]

    blocks = []
    for key in order:
        if key not in sec:
            continue
        lines = sec[key]
        heading = _heading(r.choice(HEADINGS[key]).format(name=name), style)
        if key in ("about_company", "role_summary"):
            body = " ".join(lines)
        else:
            body = "\n".join((f"{i}. " if bullet == "numbered" else bullet) + l for i, l in enumerate(lines, 1))
        blocks.append(f"{heading}\n{body}")
    if "eeo" in sec:  # usually a bare closing paragraph, sometimes with a heading
        eeo = sec["eeo"][0]
        blocks.append(eeo if r.random() < 0.6 else f"{_heading('Equal opportunity', style)}\n{eeo}")
    return "\n\n".join(blocks)


def _layout_prose(sec: dict[str, list[str]], r: random.Random) -> str:
    """No headings: everything as paragraphs, as in short or copy-pasted posts."""
    def lower_first(s: str) -> str:
        return s[0].lower() + s[1:]

    paras = [" ".join(sec["about_company"] + sec["role_summary"])]
    duties = [lower_first(d.rstrip(".")) for d in sec["responsibilities"]]
    paras.append(f"In this role you will {duties[0]}. You will also {_join(duties[1:])}.")
    paras.append("To succeed, you will need: " + " ".join(sec["requirements"]))
    if "nice_to_have" in sec:
        paras.append("It is a plus if you have " + _join([lower_first(n.rstrip(".")) for n in sec["nice_to_have"]]) + ".")
    paras.append(" ".join(sec["work_details"] + sec["benefits"]))
    if "eeo" in sec:
        paras.append(sec["eeo"][0])
    return "\n\n".join(paras)


# ---------------------------------------------------------------- entry point


def generate_description(job: dict, company: dict, skills: dict[str, list[tuple[str, float | None]]]) -> str:
    """Return the JD text for one job.

    job and company are plain dicts of the TalentMatch rows (missing numbers as None);
    skills is {"required": [(name, min_years), ...], "nice": [...]} with display names.
    """
    r = _rng(job["job_id"])
    sec = _sections(job, company, skills, r)
    if r.random() < 0.15:
        return _layout_prose(sec, r)
    return _layout_sections(sec, company["name"], r)


def template_text() -> str:
    """All fixed template text joined together, for the skill-neutral check."""
    parts: list[str] = []
    for bank in (PRODUCT, PRODUCT_SHORT, COMPANY_INTRO, TEAM, RESPONSIBILITIES, SENIORITY_SUMMARY, SENIORITY_DUTIES, EDUCATION, HEADINGS):
        for v in bank.values():
            parts.extend(v)
    parts += list(FIELD.values()) + SCALE + STAGE + SKILL_LINE + SKILL_LINE_YEARS + NICE_LINE + SOFT + BENEFITS + EEO
    parts += [s for steps in HIRING_STEPS for s in steps]
    return "\n".join(p.replace("{", "").replace("}", "") for p in parts)
