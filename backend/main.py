from __future__ import annotations

import os
import re
from io import BytesIO
from typing import Any

import pdfplumber
import spacy
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel


# ── NLP bootstrap ──────────────────────────────────────────────────────────────

def _load_pipeline() -> spacy.language.Language:
    try:
        return spacy.load("en_core_web_sm")
    except OSError:
        import subprocess
        subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"], check=True)
        return spacy.load("en_core_web_sm")


_nlp = _load_pipeline()


# ── Clause / provision signals ─────────────────────────────────────────────────

_PROVISION_SIGNALS: dict[str, list[str]] = {
    "Termination": [
        r"terminat(?:e|ion|ed|ing)\b",
        r"end\s+(?:of\s+)?(?:this\s+)?(?:agreement|contract)",
        r"expir(?:e|ation|y)\b",
    ],
    "Confidentiality / NDA": [
        r"confidential(?:ity|ly)?\b",
        r"non-disclosure\b",
        r"proprietary\s+information",
        r"trade\s+secret",
    ],
    "Liability": [
        r"liabilit(?:y|ies)\b",
        r"indemnif(?:y|ication)\b",
        r"hold\s+harmless",
    ],
    "Limitation of Liability": [
        r"limitation\s+of\s+liability\b",
        r"liability\s+cap\b",
        r"aggregate\s+liability\b",
        r"in\s+no\s+event\s+(?:shall|will)\b",
        r"maximum\s+liability\b",
    ],
    "Payment / Compensation": [
        r"payment\b",
        r"compensation\b",
        r"fee[s]?\b",
        r"invoice\b",
        r"salary\b",
        r"remuneration\b",
    ],
    "Intellectual Property": [
        r"intellectual\s+property\b",
        r"copyright\b",
        r"patent\b",
        r"trademark\b",
        r"ownership\s+of\s+work",
        r"work\s+made\s+for\s+hire",
    ],
    "Dispute Resolution": [
        r"arbitration\b",
        r"mediation\b",
        r"dispute\s+resolution",
        r"governing\s+law\b",
        r"jurisdiction\b",
    ],
    "Non-Compete / Non-Solicitation": [
        r"non-compete\b",
        r"non\s+compete\b",
        r"restraint\s+of\s+trade",
        r"competitive\s+activity",
        r"non-solicit(?:ation)?\b",
        r"solicit(?:ing)?\s+(?:employees?|clients?|customers?)\b",
    ],
    "Force Majeure": [
        r"force\s+majeure\b",
        r"act\s+of\s+god",
        r"beyond\s+(?:the\s+)?(?:reasonable\s+)?control",
        r"pandemic\b",
        r"natural\s+disaster\b",
    ],
    "Renewal & Term": [
        r"auto(?:matic)?(?:ally)?\s+renew",
        r"renewal\b",
        r"evergreen\s+clause",
        r"initial\s+term\b",
        r"term\s+of\s+(?:this\s+)?(?:agreement|contract)\b",
    ],
    "Warranties & Representations": [
        r"warrant(?:y|ies|s)\b",
        r"representation[s]?\b",
        r"as-is\b",
        r"disclaimer\b",
        r"fitness\s+for\s+(?:a\s+)?particular\s+purpose",
    ],
    "Data Protection & Privacy": [
        r"personal\s+data\b",
        r"data\s+protection\b",
        r"privacy\b",
        r"gdpr\b",
        r"data\s+subject\b",
        r"data\s+processor\b",
        r"data\s+controller\b",
        r"personal\s+information\b",
    ],
    "Assignment & Transfer": [
        r"assign(?:ment|able)?\b",
        r"transfer\s+(?:of\s+)?(?:rights|obligations|agreement)\b",
        r"successors?\s+and\s+assigns?\b",
        r"novation\b",
    ],
    "Governing Law & Jurisdiction": [
        r"governed\s+by\s+(?:the\s+)?laws?\s+of\b",
        r"governing\s+law\b",
        r"choice\s+of\s+law\b",
        r"courts?\s+of\b",
        r"exclusive\s+jurisdiction\b",
    ],
    "Indemnification": [
        r"indemnif(?:y|ication|ied)\b",
        r"hold\s+harmless\b",
        r"defend\s+and\s+indemnif",
        r"indemnitor\b",
        r"indemnitee\b",
    ],
    "Confidentiality Period": [
        r"confidentiality\s+period\b",
        r"confidentiality\s+obligation\b",
        r"survive\s+(?:the\s+)?(?:termination|expiration)\b",
    ],
    "Entire Agreement / Severability": [
        r"entire\s+agreement\b",
        r"supersedes?\s+(?:all\s+)?(?:prior|previous)\b",
        r"severab(?:le|ility)\b",
        r"invalid\s+or\s+unenforceable\b",
    ],
    "Notices": [
        r"\bnotice[s]?\b.*\bwriting\b",
        r"written\s+notice\b",
        r"notice\s+(?:shall|must)\s+be\s+(?:given|provided|sent)\b",
    ],
}

# ── Risk vocabulary ────────────────────────────────────────────────────────────

_HAZARD_VOCABULARY: dict[str, list[str]] = {
    "high": [
        "unlimited liability", "sole discretion", "irrevocable",
        "waive all rights", "indemnify and hold harmless",
        "perpetual license", "assign without consent",
        "unilateral termination", "liquidated damages",
        "personal guarantee", "class action waiver",
    ],
    "medium": [
        "automatic renewal", "non-compete", "exclusivity",
        "binding arbitration", "no warranty", "as-is",
        "unlimited", "in perpetuity", "non-solicitation",
        "consequential damages", "indirect damages",
    ],
    "low": [
        "notice period", "30 days", "reasonable efforts",
        "mutual agreement", "good faith", "best efforts",
        "written consent", "prior approval",
    ],
}

# ── Red flag specifications ────────────────────────────────────────────────────

_RED_FLAG_SPECS: list[dict[str, str]] = [
    {"pattern": r"unlimited\s+liability",                              "severity": "critical", "label": "Unlimited Liability Exposure"},
    {"pattern": r"irrevocable",                                        "severity": "high",     "label": "Irrevocable Terms"},
    {"pattern": r"waive[s]?\s+(?:all\s+)?(?:rights?|claims?)",       "severity": "critical", "label": "Rights / Claims Waiver"},
    {"pattern": r"perpetual\s+(?:license|rights?|term|grant|basis)",  "severity": "high",     "label": "Perpetual Obligations"},
    {"pattern": r"auto(?:matic)?(?:ally)?\s+renew",                   "severity": "medium",   "label": "Auto-Renewal Clause"},
    {"pattern": r"unilateral(?:ly)?\s+(?:terminate|amend|modify|change)", "severity": "high", "label": "Unilateral Modification Rights"},
    {"pattern": r"assign[s]?\s+(?:this\s+)?(?:agreement|contract)\s+without\s+(?:prior\s+)?(?:written\s+)?consent", "severity": "high", "label": "Assignment Without Consent"},
    {"pattern": r"liquidated\s+damages",                               "severity": "medium",   "label": "Liquidated Damages"},
    {"pattern": r"class\s+action\s+waiver",                            "severity": "high",     "label": "Class Action Waiver"},
    {"pattern": r"binding\s+arbitration",                              "severity": "medium",   "label": "Mandatory Arbitration"},
    {"pattern": r"sole\s+discretion",                                  "severity": "high",     "label": "Sole Discretion Power"},
    {"pattern": r"no\s+warrant(?:y|ies)",                              "severity": "medium",   "label": "No Warranty Clause"},
    {"pattern": r"\bas.is\b",                                          "severity": "medium",   "label": "As-Is / No Guarantee"},
    {"pattern": r"non.compete",                                        "severity": "medium",   "label": "Non-Compete Restriction"},
    {"pattern": r"personal\s+guarantee",                               "severity": "high",     "label": "Personal Guarantee Required"},
    {"pattern": r"in\s+perpetuity",                                    "severity": "high",     "label": "Perpetual Term"},
    {"pattern": r"exclusiv(?:e|ity)",                                  "severity": "medium",   "label": "Exclusivity Restriction"},
    {"pattern": r"consequential\s+damages",                            "severity": "medium",   "label": "Consequential Damages Exposure"},
    {"pattern": r"penalty\s+(?:clause|interest|fee)",                  "severity": "medium",   "label": "Penalty Clause"},
    {"pattern": r"non.solicit(?:ation)?",                              "severity": "medium",   "label": "Non-Solicitation Clause"},
    {"pattern": r"indemnif(?:y|ication).*?(?:costs?|fees?|expenses?|losses?)", "severity": "high", "label": "Broad Indemnification Scope"},
    {"pattern": r"without\s+(?:any\s+)?(?:prior\s+)?notice",          "severity": "medium",   "label": "No-Notice Termination"},
    {"pattern": r"at\s+will",                                          "severity": "low",      "label": "At-Will Relationship"},
    {"pattern": r"best\s+efforts\b",                                   "severity": "low",      "label": "Best Efforts Standard"},
]

# ── Document type classifier ───────────────────────────────────────────────────

_DOC_TYPE_SIGNALS: dict[str, list[str]] = {
    "Non-Disclosure Agreement (NDA)": [
        r"non-disclosure", r"\bnda\b", r"confidentiality\s+agreement",
        r"trade\s+secret", r"proprietary\s+information", r"disclosing\s+party",
    ],
    "Employment Agreement": [
        r"employment\s+agreement", r"\bemployee\b", r"\bemployer\b",
        r"\bsalary\b", r"at.will\s+employment", r"job\s+title",
        r"place\s+of\s+work", r"hours\s+of\s+work",
    ],
    "Service Agreement": [
        r"service[s]?\s+agreement", r"statement\s+of\s+work",
        r"deliverable[s]?\b", r"service\s+provider",
        r"professional\s+services?\b",
    ],
    "Software / SaaS License": [
        r"software\s+license", r"\bsaas\b", r"subscription\b",
        r"end.user\s+license", r"\beula\b", r"source\s+code\b",
        r"api\s+access\b", r"cloud\s+service[s]?\b",
    ],
    "Lease Agreement": [
        r"lease\s+agreement", r"\btenancy\b", r"\blandlord\b",
        r"\btenant\b", r"\bpremises\b", r"\brent\b", r"security\s+deposit\b",
    ],
    "Purchase / Sale Agreement": [
        r"purchase\s+agreement", r"sale\s+of\s+goods", r"purchase\s+price\b",
        r"\bbuyer\b", r"\bseller\b", r"purchase\s+order\b",
        r"bill\s+of\s+sale\b",
    ],
    "Partnership Agreement": [
        r"partnership\s+agreement", r"general\s+partner\b",
        r"limited\s+partner\b", r"profit\s+sharing\b",
        r"joint\s+venture\b",
    ],
    "Consulting Agreement": [
        r"consulting\s+agreement", r"\bconsultant\b",
        r"independent\s+contractor\b", r"consulting\s+fee[s]?\b",
        r"scope\s+of\s+(?:work|services)\b",
    ],
    "Terms of Service": [
        r"terms\s+of\s+service", r"terms\s+of\s+use",
        r"user\s+agreement\b", r"acceptable\s+use\b",
        r"platform\s+(?:terms|agreement)\b",
    ],
    "Loan / Credit Agreement": [
        r"loan\s+agreement", r"promissory\s+note\b",
        r"\blender\b", r"\bborrower\b", r"interest\s+rate\b",
        r"\brepayment\b", r"\bprincipal\b", r"credit\s+facility\b",
    ],
    "Settlement Agreement": [
        r"settlement\s+agreement", r"\bsettlement\b",
        r"full\s+and\s+final\s+settlement\b",
        r"release\s+of\s+claims?\b", r"without\s+admission\b",
    ],
    "Shareholders Agreement": [
        r"shareholders?\s+agreement", r"\bshareholder[s]?\b",
        r"share\s+transfer\b", r"drag.along\b", r"tag.along\b",
        r"pre.emption\b",
    ],
}

# ── Compiled regex patterns ────────────────────────────────────────────────────

_OBLIGATION_RE = re.compile(
    r"\b(?:shall|must|is\s+required\s+to|are\s+required\s+to|agrees?\s+to"
    r"|undertakes?\s+to|commits?\s+to|is\s+obligated\s+to|will\s+ensure"
    r"|will\s+provide|will\s+maintain|will\s+comply)\b",
    re.IGNORECASE,
)
_RIGHTS_RE = re.compile(
    r"\b(?:may\b|has\s+the\s+right\s+to|have\s+the\s+right\s+to"
    r"|is\s+entitled\s+to|are\s+entitled\s+to|reserves?\s+the\s+right"
    r"|is\s+permitted\s+to|are\s+permitted\s+to|may\s+elect\s+to"
    r"|at\s+(?:its|their|his|her)\s+(?:sole\s+)?discretion)\b",
    re.IGNORECASE,
)
_DEFINITION_RE = re.compile(
    r'"([A-Z][^"]{1,60})"\s+(?:means?|refers?\s+to|is\s+defined\s+as|shall\s+mean|shall\s+refer\s+to)\s+([^"\.]{15,300}?)(?:\.|;)',
    re.IGNORECASE,
)
_JURISDICTION_RE = re.compile(
    r"governed\s+by\s+(?:and\s+construed\s+(?:in\s+accordance\s+)?with\s+)?(?:the\s+)?laws?\s+of\s+(?:the\s+)?([A-Z][a-zA-Z\s,]{3,60}?)(?=\.|,|\s+without|\s+and|\s+any)",
    re.IGNORECASE,
)
_NOTICE_RE = re.compile(
    r"\b(\d+)\s+(day|week|month)s?\s+(?:prior\s+)?(?:written\s+)?notice\b",
    re.IGNORECASE,
)
_PARTY_RE = re.compile(
    r"(?:between|by\s+and\s+between)\s+([A-Z][^\n,\.;]{3,70}?)(?:\s*[\(,].*?)?\s+(?:and|&)\s+([A-Z][^\n,\.;]{3,70}?)(?=\s*[\(,\.\n]|$)",
    re.MULTILINE,
)
_SENTENCE_SPLIT = re.compile(r'(?<=[.!?])\s+')
_NER_BUCKET: dict[str, str] = {
    "PERSON": "persons",
    "ORG":    "organizations",
    "DATE":   "dates_ner",
    "TIME":   "dates_ner",
    "GPE":    "locations",
    "LOC":    "locations",
}
_CALENDAR_RE = re.compile(
    r"\b(?:\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4}"
    r"|\d{4}[\/\-]\d{1,2}[\/\-]\d{1,2}"
    r"|(?:January|February|March|April|May|June|July|August"
    r"|September|October|November|December)\s+\d{1,2},?\s+\d{4})\b",
    re.IGNORECASE,
)
_CURRENCY_RE = re.compile(
    r"(?:USD|EUR|GBP|INR|₹|\$|€|£)\s*[\d,]+(?:\.\d{1,2})?"
    r"|[\d,]+(?:\.\d{1,2})?\s*(?:USD|EUR|GBP|INR)",
    re.IGNORECASE,
)
_TIMESPAN_RE = re.compile(r"\b\d+\s+(?:day|week|month|year)s?\b", re.IGNORECASE)


# ── Analysis engine ────────────────────────────────────────────────────────────

class ContractEngine:
    """
    Comprehensive legal document analysis engine.
    Extracts: document type, parties, clauses, risk, red flags,
    obligations, rights, definitions, jurisdiction, notice periods,
    named entities, and key metrics. Computes a health score.
    """

    def __init__(self, body: str) -> None:
        self._body = body
        self._lower = body.lower()
        self._sentences = [
            s.strip() for s in _SENTENCE_SPLIT.split(body) if len(s.strip()) > 25
        ]

    # ── Document type ──────────────────────────────────────────────────────────

    def classify(self) -> str:
        best_label, best_score = "Legal Document", 0
        for label, signals in _DOC_TYPE_SIGNALS.items():
            score = sum(len(re.findall(sig, self._lower)) for sig in signals)
            if score > best_score:
                best_score, best_label = score, label
        return best_label if best_score >= 2 else "Legal Document"

    # ── Parties ────────────────────────────────────────────────────────────────

    def parties(self, org_entities: list[str]) -> list[str]:
        found: list[str] = []
        for m in _PARTY_RE.finditer(self._body[:4000]):
            for grp in (m.group(1), m.group(2)):
                cleaned = grp.strip().rstrip(",.")
                if cleaned and len(cleaned) > 2:
                    found.append(cleaned)
        if not found:
            found = org_entities[:4]
        seen: set[str] = set()
        unique: list[str] = []
        for p in found:
            k = p.lower()
            if k not in seen:
                seen.add(k)
                unique.append(p)
        return unique[:4]

    # ── Clause / provision detection ──────────────────────────────────────────

    def provisions(self) -> list[dict[str, Any]]:
        hits: list[dict[str, Any]] = []
        for label, signals in _PROVISION_SIGNALS.items():
            tally, excerpt = 0, ""
            for sig in signals:
                tally += len(re.findall(sig, self._lower))
                if not excerpt:
                    match = next(
                        (s[:300] for s in self._sentences if re.search(sig, s.lower())),
                        "",
                    )
                    if match:
                        excerpt = match
            if tally:
                hits.append({"clause": label, "snippet": excerpt, "mentions": tally})
        return sorted(hits, key=lambda h: h["mentions"], reverse=True)

    # ── Hazard scoring ────────────────────────────────────────────────────────

    def hazard(self) -> dict[str, Any]:
        found = {
            tier: [phrase for phrase in vocab if phrase in self._lower]
            for tier, vocab in _HAZARD_VOCABULARY.items()
        }
        weighted = (
            len(found["high"]) * 3.0
            + len(found["medium"]) * 1.5
            + len(found["low"]) * 0.5
        )
        band = "High" if weighted >= 6 else "Medium" if weighted >= 3 else "Low"
        return {"overall": band, "score": round(weighted, 1), "details": found}

    # ── Red flags ─────────────────────────────────────────────────────────────

    def red_flags(self) -> list[dict[str, str]]:
        found: list[dict[str, str]] = []
        seen_labels: set[str] = set()
        sev_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}

        for spec in _RED_FLAG_SPECS:
            pat = re.compile(spec["pattern"], re.IGNORECASE | re.DOTALL)
            if not pat.search(self._lower):
                continue
            label = spec["label"]
            if label in seen_labels:
                continue
            seen_labels.add(label)
            excerpt = next(
                (s[:280] for s in self._sentences if pat.search(s.lower())),
                "",
            )
            found.append({"label": label, "severity": spec["severity"], "excerpt": excerpt})

        found.sort(key=lambda x: sev_order.get(x["severity"], 9))
        return found

    # ── Obligation sentences ──────────────────────────────────────────────────

    def obligations(self) -> list[str]:
        seen: set[str] = set()
        results: list[str] = []
        for sent in self._sentences:
            if not (30 <= len(sent) <= 500):
                continue
            if _OBLIGATION_RE.search(sent):
                key = sent[:55].lower()
                if key not in seen:
                    seen.add(key)
                    results.append(sent)
            if len(results) >= 14:
                break
        return results

    # ── Rights sentences ──────────────────────────────────────────────────────

    def rights(self) -> list[str]:
        seen: set[str] = set()
        results: list[str] = []
        for sent in self._sentences:
            if not (30 <= len(sent) <= 500):
                continue
            if _RIGHTS_RE.search(sent):
                key = sent[:55].lower()
                if key not in seen:
                    seen.add(key)
                    results.append(sent)
            if len(results) >= 10:
                break
        return results

    # ── Defined terms ─────────────────────────────────────────────────────────

    def definitions(self) -> list[dict[str, str]]:
        seen: set[str] = set()
        results: list[dict[str, str]] = []
        for m in _DEFINITION_RE.finditer(self._body):
            term = m.group(1).strip()
            meaning = m.group(2).strip()
            if term.lower() not in seen and len(meaning) > 10:
                seen.add(term.lower())
                results.append({"term": term, "meaning": meaning})
            if len(results) >= 15:
                break
        return results

    # ── Governing jurisdiction ────────────────────────────────────────────────

    def jurisdiction(self) -> str:
        m = _JURISDICTION_RE.search(self._body[:8000])
        return m.group(1).strip().rstrip("., ") if m else ""

    # ── Notice periods ────────────────────────────────────────────────────────

    def notice_periods(self) -> list[dict[str, str]]:
        seen: set[str] = set()
        results: list[dict[str, str]] = []
        for m in _NOTICE_RE.finditer(self._body):
            label = f"{m.group(1)} {m.group(2)}{'s' if int(m.group(1)) != 1 else ''}"
            if label in seen:
                continue
            seen.add(label)
            start = max(0, m.start() - 80)
            end = min(len(self._body), m.end() + 100)
            context = re.sub(r'\s+', ' ', self._body[start:end]).strip()
            results.append({"period": label, "context": context})
            if len(results) >= 6:
                break
        return results

    # ── Named-entity extraction ───────────────────────────────────────────────

    def entities(self) -> dict[str, list[str]]:
        doc = _nlp(self._body[:100_000])
        buckets: dict[str, list[str]] = {b: [] for b in set(_NER_BUCKET.values())}
        seen: set[str] = set()
        for ent in doc.ents:
            target = _NER_BUCKET.get(ent.label_)
            if target and ent.text not in seen:
                seen.add(ent.text)
                buckets[target].append(ent.text)
        return {k: v[:12] for k, v in buckets.items()}

    # ── Surface metrics ───────────────────────────────────────────────────────

    def metrics(self) -> dict[str, Any]:
        token_count = len(self._body.split())
        return {
            "dates":           list(dict.fromkeys(_CALENDAR_RE.findall(self._body)))[:8],
            "amounts":         list(dict.fromkeys(_CURRENCY_RE.findall(self._body)))[:8],
            "durations":       list(dict.fromkeys(_TIMESPAN_RE.findall(self._body)))[:8],
            "word_count":      token_count,
            "sentence_count":  len(_SENTENCE_SPLIT.split(self._body)),
            "reading_minutes": max(1, round(token_count / 200)),
        }

    # ── Health score ──────────────────────────────────────────────────────────

    def health_score(self, risk_score: float, flags: list[dict]) -> tuple[int, str]:
        score = 100
        for flag in flags:
            deduction = {"critical": 22, "high": 14, "medium": 7, "low": 3}
            score -= deduction.get(flag["severity"], 0)
        score -= min(22, int(risk_score * 2.2))
        score = max(5, min(100, score))
        if score >= 85:
            label = "Excellent"
        elif score >= 70:
            label = "Good"
        elif score >= 50:
            label = "Fair"
        elif score >= 30:
            label = "Concerning"
        else:
            label = "High Risk"
        return score, label

    # ── Full report ───────────────────────────────────────────────────────────

    def report(self) -> dict[str, Any]:
        entity_data     = self.entities()
        found_clauses   = self.provisions()
        hazard_profile  = self.hazard()
        flag_list       = self.red_flags()
        health, hlabel  = self.health_score(hazard_profile["score"], flag_list)
        obligation_list = self.obligations()
        rights_list     = self.rights()
        def_list        = self.definitions()
        surface         = self.metrics()
        party_list      = self.parties(entity_data.get("organizations", []))
        doc_type        = self.classify()
        juris           = self.jurisdiction()
        notices         = self.notice_periods()

        top_labels    = [c["clause"] for c in found_clauses[:5]]
        critical_hits = hazard_profile["details"]["high"]

        briefing = (
            f"This {doc_type.lower()} contains {len(found_clauses)} detected clause type(s). "
            + (f"Key provisions include: {', '.join(top_labels)}. " if top_labels else "")
            + f"Overall risk level is assessed as {hazard_profile['overall']}. "
            + (f"Critical terms flagged: {', '.join(critical_hits[:3])}. " if critical_hits else "No critical risk terms detected. ")
            + (f"Governed by the laws of {juris}. " if juris else "")
            + f"Document health score: {health}/100 ({hlabel}). "
            + "Review all flagged clauses carefully before signing."
        )

        return {
            "document_type":  doc_type,
            "health_score":   health,
            "health_label":   hlabel,
            "summary":        briefing,
            "parties":        party_list,
            "jurisdiction":   juris,
            "notice_periods": notices,
            "clauses":        found_clauses,
            "risk":           hazard_profile,
            "red_flags":      flag_list,
            "obligations":    obligation_list,
            "rights":         rights_list,
            "definitions":    def_list,
            "entities":       entity_data,
            "key_info":       surface,
        }


# ── PDF extraction ─────────────────────────────────────────────────────────────

def pdf_to_text(raw: bytes) -> str:
    pages: list[str] = []
    with pdfplumber.open(BytesIO(raw)) as doc:
        for page in doc.pages:
            chunk = page.extract_text()
            if chunk:
                pages.append(chunk)
    return "\n".join(pages).strip()


# ── FastAPI app ────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Lex — Legal Analysis API",
    version="3.0.0",
    description=(
        "Comprehensive NLP-powered legal document analysis: "
        "document classification, clause detection, risk scoring, red flags, "
        "obligation & rights extraction, definition parsing, entity recognition."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class TextPayload(BaseModel):
    text: str


def _guard(body: str, floor: int = 50) -> None:
    if len(body.strip()) < floor:
        raise HTTPException(status_code=400, detail="Document is too short to analyze.")


@app.post("/analyze/text")
async def ingest_text(payload: TextPayload) -> dict[str, Any]:
    _guard(payload.text)
    return ContractEngine(payload.text).report()


@app.post("/analyze/pdf")
async def ingest_pdf(file: UploadFile = File(...)) -> dict[str, Any]:
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")
    raw = await file.read()
    try:
        body = pdf_to_text(raw)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Could not parse PDF: {exc}")
    _guard(body)
    return ContractEngine(body).report()


@app.get("/health")
async def ping() -> dict[str, str]:
    return {"status": "ok", "model": "en_core_web_sm", "version": "3.0.0"}


# ── Static UI ──────────────────────────────────────────────────────────────────

_ui_dir = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "frontend"))
if os.path.isdir(_ui_dir):
    app.mount("/", StaticFiles(directory=_ui_dir, html=True), name="ui")
