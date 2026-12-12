"""Builds the SafeSemantics and BuildRight pages from the rules in their repositories.

Usage: python3 tools/build.py <safesemantics checkout> <buildright checkout>
"""
import html
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SMALL = {"and", "of", "the", "a", "in", "to", "or", "for", "by", "with"}


def load(path):
    groups, rule = {}, None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            group = groups.setdefault(line[3:].strip(), [])
        elif line.startswith("### [ID:"):
            rule = {"id": line[8:].split("]")[0].strip()}
            group.append(rule)
        elif rule and (m := re.match(r"\*\*(.+?):\*\*\s*(.*)", line)):
            rule[m[1].lower()] = m[2].strip()
    return groups


def title(rule):
    """Enforce_Least_Privilege -> Enforce least privilege, keeping acronyms."""
    words = rule["action"].replace("_", " ").split()
    return " ".join(w if i == 0 or (w.isupper() and len(w) > 1) or any(c.isupper() for c in w[1:]) else w.lower()
                    for i, w in enumerate(words))


def browser(groups, names):
    out = []
    for name, rules in groups.items():
        items = "\n".join(
            f'<li><b>{html.escape(title(r))}</b><p>{html.escape(r["logic"])}</p><code>{html.escape(r["id"])}</code></li>' for r in rules)
        out.append(f'<details><summary>{html.escape(names.get(name, name))} <span>({len(rules)} rules)</span></summary>\n<ul class="rules">\n{items}\n</ul></details>')
    return "\n".join(out)


def page(slug, **v):
    t = (ROOT / "tools" / f"{slug}.html").read_text(encoding="utf-8")
    shell = (ROOT / "tools" / "shell.html").read_text(encoding="utf-8")
    meta, body = t.split("\n---\n", 1)
    v = dict(line.split(": ", 1) for line in meta.splitlines()) | v  # text first, as it can contain the numbers
    out = shell.replace("{{body}}", body)
    for k, x in v.items():
        out = out.replace("{{" + k + "}}", str(x))
    assert "{{" not in out, re.findall(r"{{.*?}}", out)
    (ROOT / slug).mkdir(exist_ok=True)
    (ROOT / slug / "index.html").write_text(out, encoding="utf-8")
    print(slug, len(out))


safe = load(Path(sys.argv[1]) / "safesemantics.md")
page("safesemantics", total=sum(map(len, safe.values())), topics=len(safe), rules=browser(safe, {
    "Jailbreak Attack Patterns": "Jailbreaks", "MITRE ATLAS AI Attacks": "MITRE ATLAS tactics", "Model Governance": "Model governance",
    "Privacy Regulations AI": "Privacy regulations", "Hallucination Defense": "Hallucination defence",
    "Multimodal Attack Vectors": "Image, audio and video attacks", "Data Exfiltration Attacks": "Data exfiltration",
    "API Abuse Attacks": "API abuse", "Prompt Injection Attacks": "Prompt injection", "Supply Chain AI Security": "Supply chain",
    "Content Safety Attacks": "Content safety", "RAG Security": "Retrieval (RAG) security", "AI Incident Response": "Incident response",
    "Agent Exploitation Attacks": "Agent exploitation"}))

build = load(Path(sys.argv[2]) / "buildright.md")
starter = {k: r for k, r in build.items() if len(r) == 3 and [x["id"].split("_")[-2] for x in r] == ["CORE", "SEC", "PERF"]}
own = {k: r for k, r in build.items() if k not in starter}
page("buildright", total=sum(map(len, build.values())), own=sum(map(len, own.values())), starters=len(starter),
     starter_rules=sum(map(len, starter.values())), rules=browser(own, {
         "Twelve Factor App": "Twelve-Factor App", "Clean Code SOLID": "SOLID and clean code", "CWE Top 25 Key": "CWE Top 25 (10 of the 25)",
         "OWASP Top 10 2021": "OWASP Top 10 (2021 edition)", "Enterprise_Standards": "Logging and health checks", "Enterprise Standards": "Logging and health checks"}))
