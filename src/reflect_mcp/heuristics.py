"""Deterministic, non-LLM verification checks.

The Critic gives a *semantic* signal (a second model's judgement); these checks
give a *structural* signal that costs nothing and can't hallucinate. The gate
combines both. Concretely we check:

  - grounding:   is a committed value actually present in the source text?
                 A currency code also grounds on an unambiguous written name
                 ("US Dollars" for USD); a bare "dollars" names no currency.
  - arithmetic:  does subtotal + tax reconcile to total?
  - date format: does invoice_date parse as ISO 8601?
  - date grounding: does that ISO date appear in the source in some supported
                 written form (ISO, numeric slash/dot/dash such as DD-MM-YYYY or
                 DD/MM/YY with a 2-digit year read as 20YY, or English month name)?
  - amount-role grounding: a grounded subtotal/tax/total must match one of the
                 numbers the source *labels* for that role (e.g. "Total: 75.00"),
                 so a swapped amount or a stray number can't pass on presence alone.
  - party-role grounding: a grounded vendor_name must not appear *only* on
                 counterparty lines ("Bill to", "Ship to", ...), which name the buyer.
  - date-role grounding: a grounded invoice_date must not appear *only* as a
                 due/payment/ship/delivery date ("Due date: ..."), which an invoice
                 states but which is not the invoice's own date.
  - date order: once the source proves its numeric dates day-first or
                 month-first ("25/03/2024"), an invoice_date that reads its ambiguous
                 numeric dates ("03/04/2024") the other way is penalized.
  - identifier-role grounding: a grounded invoice_number must not appear *only*
                 on PO/order/customer/account lines when another line carries an
                 invoice-number label ("Invoice No: ..."), so a copied PO number fails.
  - document count: two or more distinct invoice-number labels penalize
                 invoice_number, since the input may hold more than one document
                 and a record stitched from both would pass every per-field check.
  - currency-code shape: currency must be an ISO 4217-shaped code (3 uppercase
                 letters), so "$" or "US Dollars" can't pass on presence alone.
  - omitted total: an explicit null total on a source that labels a total is
                 penalized, so a dropped total can't pass as an abstention.
  - omitted invoice date: an explicit null invoice_date on a source that labels
                 an invoice date ("Date: ...", "Issued ...") is penalized the same way.
  - tax rate:    when the source states exactly one tax rate ("VAT 20%"), it must
                 explain the extracted tax on subtotal, total - tax, or a tax-inclusive
                 total, so a rate read as the tax amount can't pass on presence alone.

Each check contributes a per-field factor in [0,1]; the gate multiplies the
Critic confidence by this factor, so a structurally impossible value can never
be waved through on the Critic's word alone.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field as dc_field
from datetime import date

from reflect_mcp.schema import EXTRACTION_FIELDS, InvoiceData, ProvenanceSpan

# Fields we can meaningfully ground by substring search in the source.
_TEXT_GROUNDED_FIELDS = {"vendor_name", "invoice_number", "currency"}
_NUMERIC_FIELDS = {"subtotal", "tax", "total"}

_ARITHMETIC_TOLERANCE = 0.02  # currency rounding slack

# A stated rate on a tax line ("VAT 20%", "Tax (8.875%)", "MwSt. 19 %", "TVA 20 %"):
# label, a short non-digit gap on the same line, then the number before `%`.
# "20 % VAT" is out of scope.
_TAX_RATE_RE = re.compile(
    r"\b(?:tax|vat|gst|tva|mwst|ust)\b[^\d\n]{0,15}?(\d{1,2}(?:\.\d{1,3})?)\s*%", re.IGNORECASE
)

# ISO 4217 shape only (no code list): `[A-Z]` is ASCII, used with `fullmatch`.
_CURRENCY_CODE_RE = re.compile(r"[A-Z]{3}")

# Unambiguous written names that vouch for a code the source never spells out (the
# prompt asks for "USD", so "Amounts in US Dollars" must not flag the obedient answer).
# A name only vouches for its own code; a bare "dollars"/"pounds"/"yen" names none.
# EUR is absent because a case-insensitive "EUR" already matches "euros".
_CURRENCY_NAMES = {
    code: re.compile(rf"(?<!\w)(?:{pattern})(?!\w)", re.IGNORECASE)
    for code, pattern in {
        "USD": r"(?:US|U\.S\.|United\s+States)\s+dollars?",
        "GBP": r"pounds?\s+sterling|British\s+pounds?",
        "JPY": r"Japanese\s+yen",
        "CAD": r"Canadian\s+dollars?",
        "AUD": r"Australian\s+dollars?",
    }.items()
}


def _lookahead(alternatives: list[str] | tuple[str, ...]) -> str:
    """`(?=[...])` on the alternatives' first letters. `re` can't prefix-optimize a flat
    case-insensitive alternation, so without this every char position tries every branch."""
    return f"(?=[{''.join(sorted({alt[0] for alt in alternatives}))}])"


# English month names, full and 3-letter, mapped to month numbers. Hard-coded
# (not `calendar.month_name`) because that table is locale-dependent.
_MONTH_NAMES = (
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
)
# Unique 3-letter prefix + optional rest ("jan(?:uary)?"): one branch per month, and
# the greedy rest tries the long form first, as the old longest-first alternation did.
_MONTH_BRANCHES = tuple(f"{n[:3]}(?:{n[3:]})?" if n[3:] else n for n in _MONTH_NAMES)
_MONTH_RE = _lookahead(_MONTH_NAMES) + "(?:" + "|".join(_MONTH_BRANCHES) + ")"
# Per-month readers built from the same branches and flag as the date patterns, so
# any token `_MONTH_RE` matches ("APRİL", "ſep") reads back; a `lower()` dict key can't.
_MONTH_READERS = tuple(re.compile(b, re.IGNORECASE) for b in _MONTH_BRANCHES)

# Supported written date forms. Digit lookarounds stop a token matching inside a longer
# digit run ("12026-03-145"). Only the newly admitted numeric shapes (a dash or a 2-digit
# year) also refuse a word+separator prefix or separator+digit tail ("INV-15-03-24");
# group 1 marks the legacy 4-digit slash/dot shape, kept as it was so unspaced ranges
# ("25/03/2024-31/03/2024") and "INV/15/03/2024" still read. Month names may add "15th",
# "of", "Mar.", a comma or one repeated -/ ("15-Mar-2024"); a 2-digit year there never reads.
_ISO_DATE_RE = re.compile(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)")
_NUMERIC_DATE_RE = re.compile(
    r"(?<!\d)(?:(?=\d{1,2}([/.])\d{1,2}\1\d{4}(?!\d))|(?<!\w[/.-]))"
    r"(\d{1,2})([/.-])(\d{1,2})\3(\d{4}(?!\d)(?(1)|(?![/.-]\d))|\d{2}(?!\d)(?![/.-]\d))"
)
_MONTH_FIRST_RE = re.compile(
    rf"(?<![a-z])({_MONTH_RE})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})(?!\d)", re.IGNORECASE
)
_DAY_FIRST_RE = re.compile(  # group 2 = separator: no mixed "15-Mar/2024", no "INV-15-Mar"
    rf"(?<!\d)(?:(?<!\w[/.-])|(?=\d+[a-z]*\s))(\d{{1,2}})(?:st|nd|rd|th)?(?:\s+of)?(\s+|[-/])({_MONTH_RE})\.?"
    rf"(?:,?\s+|(?<=\w)\2)(\d{{4}})(?!\d)", re.IGNORECASE)
_DATE_PATTERNS = (_ISO_DATE_RE, _NUMERIC_DATE_RE, _MONTH_FIRST_RE, _DAY_FIRST_RE)

# Amount-role labels, English plus French/German (a locale-blind label list would
# leave those invoices unchecked). The letter lookarounds stop a label matching
# inside a word ("Internet" is not "net", "Must" is not "ust"); the `sub`/`sous`
# lookbehinds keep "Sub-total" and "Sous-total" from also counting as a total label.
_ROLE_LABELS = {
    "subtotal": (
        r"sub-?total|sub total|net"
        r"|nettobetrag|netto|zwischensumme|sous-total|sous total|total ht|montant ht"
    ),
    "tax": r"tax|vat|gst|tva|mwst|ust",
    "total": (
        r"(?<!sub)(?<!sub-)(?<!sub )(?<!sous-)(?<!sous )"
        r"(?:grand total|amount due|total|montant ttc|gesamtbetrag|rechnungsbetrag|endbetrag|bruttobetrag)"
    ),
}
# Per-role text that must not follow the label. "Total HT" (hors taxes) is the net
# amount, so it must not vouch for the grand total; scoped to the total role so
# "Net HT: 100.00" keeps labelling subtotal.
_ROLE_LABEL_VETO = {"total": r"(?![ \t]*h\.?t(?![a-z]))"}
# A labelled number sits on the label's line, at most 25 non-digit chars after
# it, optionally currency-prefixed, written with exactly two decimals in US
# ("1,234.03") or EU decimal-comma ("1.234,03") form. The strict money form keeps
# IDs and quantities ("Order 12", "Total: 15") from labelling.
_MONEY_TOKEN = (
    # each form keeps its own bound: only the EU branch vetoes a trailing ",<digit>"
    r"((?:\d{1,3}(?:,\d{3})+|\d+)\.\d{2}(?!\d)"
    r"|(?:\d{1,3}(?:\.\d{3})+|\d+),\d{2}(?!\d)(?!,\d))"
)
_LABELLED_AMOUNT_RES = {
    role: re.compile(  # lookahead letters read off the labels, so none can be excluded
        _lookahead(re.sub(r"\(\?<!.*?\)|\(\?:|\)", "", labels).split("|"))
        + rf"(?<![a-z])(?:{labels})(?![a-z]){_ROLE_LABEL_VETO.get(role, '')}[^\d\n]{{0,25}}?(?:[$€£]\s*)?"
        + _MONEY_TOKEN,
        re.IGNORECASE,
    )
    for role, labels in _ROLE_LABELS.items()
}


# Counterparty labels: a line that names the *buyer/recipient*, not the seller.
# Only explicit "<verb> to" forms; bare "customer"/"client" lines can name the vendor.
_COUNTERPARTY_LINE_RE = re.compile(
    r"^\s*(?:bill(?:ed)?|ship(?:ped)?|sold|deliver(?:ed)?)\s*-?\s*to\b", re.IGNORECASE
)


# Date-role labels: label text before a date token that marks it as a due,
# payment, ship or delivery date -- a date the invoice states, but not its date.
# Whole words only, so "Shipment ref 2026-07-31" stays unlabelled.
_OTHER_DATE_LABEL_RE = re.compile(
    r"(?<![a-z])(?:due|pay(?:ment)?\s+by|ship(?:ped|ping)?|deliver(?:y|ed))(?![a-z])",
    re.IGNORECASE,
)
# Invoice-date labels: label text ending in an invoice-date phrase, or a bare
# "date" that no word qualifies, so "Date:" counts but "Order date"/"Due Date" don't.
_INVOICE_DATE_LABEL_RE = re.compile(
    r"(?:(?<![a-z])(?:invoice\s+date|date\s+of\s+(?:invoice|issue)|issue\s+date|date\s+issued"
    r"|issued(?:\s+on)?|dated|billing\s+date)|(?<![a-z])(?<![a-z]\s)date)[\s:.#-]*$",
    re.IGNORECASE,
)


# Identifier-role labels: a line that starts with another document's identifier
# (PO, order, customer, account). Whole words only ("Orderly" is a name), and never
# when "invoice" follows, because "Customer invoice no:" labels the invoice itself.
_OTHER_ID_LINE_RE = re.compile(
    r"^\s*(?:p\.?o\.?|purchase\s+order|order|customer|client|account|acct)(?![a-z])"
    r"(?![^\w\n]*invoice(?![a-z]))",
    re.IGNORECASE,
)
# An invoice-number label: "invoice", an optional No/Number/#/ID and colon, then a
# token with a digit -- so "Invoice date: ..." and a bare "INVOICE" title don't count.
_INVOICE_NUMBER_LABEL_RE = re.compile(
    r"(?<![a-z])invoice(?:[^\S\n]*(?:no\.?|number|#|id))?[^\S\n]*:?[^\S\n]*#?(?=[\w-]*\d)\w",
    re.IGNORECASE,
)
# The same label, but only at line start and capturing the identifier, so a header
# per document can be counted; a mid-line "payment for invoice X" is a reference.
_LINE_INVOICE_NUMBER_RE = re.compile(
    r"^[^\S\n]*invoice(?:[^\S\n]*(?:no\.?|number|#|id))?[^\S\n]*:?[^\S\n]*#?([A-Za-z0-9_-]*[0-9][A-Za-z0-9_-]*)",
    re.IGNORECASE | re.MULTILINE,
)


@dataclass
class HeuristicReport:
    """Per-field deterministic factor [0,1] + human-readable reasons."""

    factors: dict[str, float] = dc_field(default_factory=dict)
    reasons: dict[str, list[str]] = dc_field(default_factory=dict)
    provenance: dict[str, list[ProvenanceSpan]] = dc_field(default_factory=dict)

    def penalize(self, field: str, factor: float, reason: str) -> None:
        # keep the harshest factor seen for a field
        self.factors[field] = min(self.factors.get(field, 1.0), factor)
        self.reasons.setdefault(field, []).append(reason)

    def factor_for(self, field: str) -> float:
        return self.factors.get(field, 1.0)

    def reason_for(self, field: str) -> str:
        return "; ".join(self.reasons.get(field, []))


def _normalize(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def _find_text_span(value: str, original_text: str) -> ProvenanceSpan | None:
    """Case-insensitive search for *value* in the original (un-normalized) text.

    Searches the original text itself rather than `text.lower()`: lowering can change
    length ("İ" becomes two chars), which would shift every later span off its value.
    """
    match = re.search(re.escape(value), original_text, re.IGNORECASE)
    if match is None:
        return None
    return ProvenanceSpan(start=match.start(), end=match.end())


def _find_currency_name_span(code: str, text: str) -> ProvenanceSpan | None:
    """Span of a written name for *code*, so a code grounded by its name still has provenance."""
    pattern = _CURRENCY_NAMES.get(code)
    match = pattern.search(text) if pattern is not None else None
    return ProvenanceSpan(start=match.start(), end=match.end()) if match else None


def _contains_ci(value: str, line: str) -> bool:
    """True when *line* contains *value* under the same rule `_find_text_span` grounds with.

    A `lower()` substring test would miss case variants across "İ" (lowering it adds
    a combining dot), so a value grounded by `re.I` would see no lines and abstain.
    """
    return re.search(re.escape(value), line, re.IGNORECASE) is not None


# A decimal-comma amount ("1.234,03", "197,03"): dot thousands groups, exactly two
# decimals after the comma. "1,234" (no 2-decimal tail) keeps its thousands reading.
# A comma followed by a space or end of text ends the amount ("tax was 43,20, and");
# only a comma-digit continuation ("1,234,567") vetoes the decimal-comma reading.
_DECIMAL_COMMA_RE = re.compile(r"(?<![\d.,])(?:\d{1,3}(?:\.\d{3})+|\d+),\d{2}(?!\d)(?!,\d)")


# A sign mark touching the amount: "-120.00", "−120.00", "-$120.00", "$-120.00",
# or accounting "(120.00)" / "($120.00)" closed right after the digits. The mark
# must not follow a letter/digit, so "INV-120.00" and "2024-120.00" stay positive;
# a spaced separator ("Total - 120.00") is not a sign. \Z, not $, so a mark on
# the previous line ("-\n120.00") never reaches across the newline.
_SIGN_PREFIX_RE = re.compile(r"(?<![A-Za-z0-9])(?:[-\u2212][$€£]?|[$€£][-\u2212]|(\()[$€£]?)\Z")


def _sign(text: str, start: int, end: int) -> int:
    """-1 when the amount token text[start:end] carries a negative mark, else 1.

    Credit notes and refunds print negatives; reading the token's digits alone
    would let a dropped sign ground silently and send a correct negative to review.
    Only a short window before the token is scanned: the longest mark ("-$", "($") is 2 chars.
    """
    m = _SIGN_PREFIX_RE.search(text, max(0, start - 3), start)
    if m is None:
        return 1
    if m.group(1) and text[end:end + 1] != ")":
        return 1
    return -1


def _amount_value(raw: str) -> float:
    """Value of a 2-decimal money token in either US ("1,234.03") or EU ("1.234,03") form.

    The mark three chars from the end is the decimal mark; the other separator only
    groups thousands, so dropping it and normalising the decimal mark reads both forms.
    """
    if raw[-3] == ".":
        return float(raw.replace(",", ""))
    return float(raw.replace(".", "").replace(",", "."))


def _find_number_span(value: float, text: str) -> ProvenanceSpan | None:
    """Find the first numeric token in *text* whose value matches.

    Decimal-comma tokens go first and their dot-fragments are skipped, so "1.234,03"
    grounds 1234.03, never the misread 1.234 (a position set keeps the skip O(1))."""
    comma = list(_DECIMAL_COMMA_RE.finditer(text))
    covered = {i for c in comma for i in range(c.start(), c.end())}
    for m in comma:
        signed = _sign(text, m.start(), m.end()) * _amount_value(m.group())
        if abs(signed - value) < 0.005:
            return ProvenanceSpan(start=m.start(), end=m.end())
    for m in re.finditer(r"\d[\d,]*\.?\d*", text):
        if m.start() in covered:
            continue  # a piece of "1.234,03" is not the number 1.234
        signed = _sign(text, m.start(), m.end()) * float(m.group().replace(",", ""))
        if abs(signed - value) < 0.005:
            return ProvenanceSpan(start=m.start(), end=m.end())
    return None


def _labelled_amounts(text: str, role: str) -> list[float]:
    """Distinct numbers the source labels for *role*, in first-occurrence order."""
    values: list[float] = []
    for m in _LABELLED_AMOUNT_RES[role].finditer(text):
        value = _sign(text, m.start(1), m.end(1)) * _amount_value(m.group(1))
        if value not in values:
            values.append(value)
    return values


# Adjustment labels between subtotal and total. Charges add and discounts subtract,
# whatever sign is printed ("Discount: -10.00" and "Discount: 10.00" mean the same
# deduction), so the optional mark is consumed and the magnitude read. \w boundaries
# keep "Coffee", "Feeder" and "éfee" from labelling a fee.
_ADJUSTMENT_LABELS = (
    (1, r"shipping|freight|delivery|handling|surcharge|fees?"),
    (-1, r"discount|rebate"),
)
_ADJUSTMENT_RES = tuple(
    (
        sign,
        re.compile(
            rf"(?<!\w)(?:{labels})(?!\w)[^\d\n]{{0,25}}?(?:[$€£]\s*)?[-\u2212]?(?:[$€£]\s*)?"
            + _MONEY_TOKEN,
            re.IGNORECASE,
        ),
    )
    for sign, labels in _ADJUSTMENT_LABELS
)


def _adjustments(text: str) -> float:
    """Signed sum of the source's labelled charge (+) and discount (-) amounts; 0.0 when none.

    Invoices with shipping, fee or discount lines total subtotal + tax + adjustments;
    without this reading every such correct extraction fails arithmetic reconciliation.
    """
    return sum(
        sign * _amount_value(m.group(1))
        for sign, rx in _ADJUSTMENT_RES
        for m in rx.finditer(text)
    )


def _check_party_role(value: str, text: str, report: HeuristicReport) -> None:
    """Penalize a vendor_name the source shows only on counterparty lines.

    Abstains when any line containing the value is not a counterparty line, so a
    vendor named in both the header and a "Bill to" line still passes.
    """
    lines = [ln for ln in text.split("\n") if _contains_ci(value, ln)]
    if lines and all(_COUNTERPARTY_LINE_RE.match(ln) for ln in lines):
        report.penalize(
            "vendor_name", 0.3,
            f"vendor {value!r} appears only on a bill-to/ship-to/sold-to line (the buyer, not the seller)",
        )


def _check_identifier_role(value: str, text: str, report: HeuristicReport) -> None:
    """Penalize an invoice_number the source shows only on PO/order/customer/account lines.

    A copied PO number is grounded by substring, so presence can't catch it. The
    check abstains unless some line carries an invoice-number label (an invoice
    identified only by "Order 5567" has no better candidate), and when any line
    containing the value is not an other-id line.
    """
    lines = [ln for ln in text.split("\n") if _contains_ci(value, ln)]
    if not _INVOICE_NUMBER_LABEL_RE.search(text):
        return
    if lines and all(_OTHER_ID_LINE_RE.match(ln) for ln in lines):
        report.penalize(
            "invoice_number", 0.3,
            f"invoice number {value!r} appears only on a PO/order/customer/account line, not the invoice-number line",
        )


def _check_document_count(text: str, report: HeuristicReport) -> None:
    """Penalize invoice_number when the source heads two or more distinct invoices.

    Two pasted invoices make every field ground somewhere and each half reconcile,
    so a record stitched from both passes every per-field check. The signal judges the
    source, not the extracted value, so it fires even on a null or correct number.
    """
    ids: dict[str, str] = {}  # case-folded -> first spelling, in order of appearance
    for match in _LINE_INVOICE_NUMBER_RE.finditer(text):
        ids.setdefault(match.group(1).casefold(), match.group(1))
    if len(ids) >= 2:
        report.penalize(
            "invoice_number", 0.3,
            f"source labels {len(ids)} invoice numbers ({', '.join(ids.values())}); "
            "input may contain more than one document",
        )


def _check_amount_role(field: str, value: float, text: str, report: HeuristicReport) -> None:
    """Penalize a grounded amount that differs from every number labelled for its role.

    Presence alone can't tell a subtotal from a tax (and arithmetic is
    commutative), so a swap or a stray "STORE #12" total would pass. The check
    abstains when the source labels nothing for the role: no label, no evidence.
    """
    labelled = _labelled_amounts(text, field)
    if not labelled or any(abs(v - value) < 0.005 for v in labelled):
        return
    shown = ", ".join(f"{v:.2f}" for v in labelled)
    report.penalize(field, 0.3, f"source labels {field} as {shown}, extraction says {value}")


def _check_tax_rate(data: InvoiceData, text: str, report: HeuristicReport) -> None:
    """Penalize a tax that the source's single stated tax rate cannot produce.

    The "10" in "Tax 10%" grounds a tax of 10.0, and arithmetic abstains when
    total is null, so a rate read as the amount would otherwise pass clean.
    Abstains on zero or several distinct rates: with more than one, the rate that
    applies to the whole invoice is unknowable, and a wrong guess would over-flag.
    """
    tax, subtotal, total = data.tax, data.subtotal, data.total
    if tax is None or (subtotal is None and total is None):
        return
    rates = {float(m.group(1)) for m in _TAX_RATE_RE.finditer(text)}
    if len(rates) != 1:
        return
    (rate,) = rates
    candidates = []
    if subtotal is not None:
        candidates.append(subtotal * rate / 100)
    if total is not None:
        candidates += [(total - tax) * rate / 100, total * rate / (100 + rate)]  # net base; tax-inclusive
    if not any(abs(c - tax) <= _ARITHMETIC_TOLERANCE for c in candidates):
        report.penalize("tax", 0.3, f"source states a {rate:g}% tax rate; no base it applies to gives tax({tax})")


def _date_readings(match: re.Match[str]) -> set[tuple[int, int, int]]:
    """All (year, month, day) readings of one matched date token.

    Numeric slash/dot dates are ambiguous between month-first and day-first, so
    both readings are returned: ambiguity must never *cause* a penalty, because
    this heuristic exists to catch invented dates, not to adjudicate locale.
    """
    if match.re is _ISO_DATE_RE:
        y, m, d = match.group(1, 2, 3)
        return {(int(y), int(m), int(d))}
    if match.re is _NUMERIC_DATE_RE:
        a, b, y = int(match.group(2)), int(match.group(4)), _year(match.group(5))
        return {(y, a, b), (y, b, a)}
    if match.re is _MONTH_FIRST_RE:
        mon, d, y = match.group(1, 2, 3)
    elif match.re is _DAY_FIRST_RE:
        d, mon, y = match.group(1, 3, 4)
    else:  # a new pattern was added without a reader here
        raise AssertionError(f"unhandled date pattern: {match.re.pattern}")
    return {(int(y), _month_number(mon), int(d))}


def _year(token: str) -> int:
    """A numeric token's year; 2 digits read as 20YY, since invoices are recent and one window beats guessing."""
    return int(token) + 2000 if len(token) == 2 else int(token)


def _month_number(token: str) -> int:
    """Month number of a token `_MONTH_RE` matched, read by the rule that matched it."""
    for number, reader in enumerate(_MONTH_READERS, 1):
        if reader.fullmatch(token):
            return number
    raise AssertionError(f"unreadable month token: {token!r}")


def _date_tokens(iso_value: date, text: str) -> list[re.Match[str]]:
    """Every token in *text* that writes *iso_value* in a supported form, in text order."""
    target = (iso_value.year, iso_value.month, iso_value.day)
    tokens = (m for p in _DATE_PATTERNS for m in p.finditer(text) if target in _date_readings(m))
    return sorted(tokens, key=re.Match.start)


def _date_role_labels(target: tuple[int, int, int], text: str) -> list[bool]:
    """For each token writing *target*, whether its label is a due/ship/delivery role.

    A token's label is the text between the previous date token on its line (or
    the line start) and the token itself, so in "Invoice date: X   Due date: Y"
    the "Due" label belongs to Y alone and X stays neutral.
    """
    labelled: list[bool] = []
    year = str(target[0])[2:]
    for line in text.split("\n"):
        if year not in line:  # every date pattern writes at least the year's last 2 digits
            continue
        tokens = sorted(
            (m for pattern in _DATE_PATTERNS for m in pattern.finditer(line)),
            key=lambda m: m.start(),
        )
        label_start = 0
        for token in tokens:
            if target in _date_readings(token):
                label = line[label_start : token.start()]
                labelled.append(_OTHER_DATE_LABEL_RE.search(label) is not None)
            label_start = token.end()
    return labelled


def _labelled_invoice_date(text: str) -> str | None:
    """The first date token whose label names it the invoice date, as the source writes it.

    Labels split exactly as in `_date_role_labels`, so in "Invoice date: X  Due date: Y"
    only X is labelled; a due/ship/delivery label never counts, even after "date".
    """
    for line in text.split("\n"):
        tokens = sorted(
            (m for pattern in _DATE_PATTERNS for m in pattern.finditer(line)),
            key=lambda m: (m.start(), -m.end()),  # longest token wins a shared start
        )
        label_start = 0
        for token in tokens:
            label = line[label_start : token.start()]
            if _INVOICE_DATE_LABEL_RE.search(label) and not _OTHER_DATE_LABEL_RE.search(label):
                return token.group(0)
            label_start = token.end()
    return None


def _check_date_role(iso_value: date, value: str, text: str, report: HeuristicReport) -> None:
    """Penalize an invoice_date that the source writes only as a due/ship/delivery date.

    Models confuse an invoice's dates more than any other field, and a copied due
    date passes plain date grounding because it *is* in the source. The check
    abstains when any token writing the value is not role-labelled: the same day
    can be both the invoice date and the ship date, and no label means no evidence.
    """
    labelled = _date_role_labels((iso_value.year, iso_value.month, iso_value.day), text)
    if labelled and all(labelled):
        report.penalize(
            "invoice_date",
            0.3,
            f"date {value!r} appears only as a due/ship/delivery date, not the invoice date",
        )


def _proven_numeric_order(text: str) -> str | None:
    """The one numeric date order (day-/month-first) the source's own tokens prove, if any.

    Only a part in 13..31 opposite a part in 1..12 is evidence; mixed or absent
    evidence is undetermined, so the "ambiguity never penalizes" rule still holds.
    """
    orders: set[str] = set()
    for m in _NUMERIC_DATE_RE.finditer(text):
        a, b = int(m.group(2)), int(m.group(4))
        if 13 <= a <= 31 and 1 <= b <= 12:
            orders.add("day-first")
        elif 13 <= b <= 31 and 1 <= a <= 12:
            orders.add("month-first")
    return next(iter(orders)) if len(orders) == 1 else None


def _check_date_order(iso_value: date, value: str, text: str, report: HeuristicReport) -> None:
    """Penalize an invoice_date that reads ambiguous numeric tokens against the document's proven order.

    Day/month swaps pass plain grounding because `_date_readings` keeps both
    readings; once the same document settles the order, the swapped reading is
    wrong. Any unambiguous token (ISO, month name, or the proven reading) vouches.
    """
    order = _proven_numeric_order(text)
    if order is None:
        return
    target = (iso_value.year, iso_value.month, iso_value.day)
    tokens = _date_tokens(iso_value, text)

    def proven(m: re.Match[str]) -> tuple[int, int, int]:
        a, b, y = int(m.group(2)), int(m.group(4)), _year(m.group(5))
        return (y, a, b) if order == "month-first" else (y, b, a)

    if tokens and all(m.re is _NUMERIC_DATE_RE and proven(m) != target for m in tokens):
        report.penalize(
            "invoice_date", 0.3, f"source writes numeric dates {order}; date {value!r} reads them the other way"
        )


def _check_date(value: str, text: str, report: HeuristicReport) -> None:
    """Validate ISO format, then ground the date (the caller pre-sets its [] provenance).

    A non-ISO value is already penalized harder (0.2) than an ungrounded one
    (0.3), so grounding is only attempted on a parseable date — stacking a
    second reason on an unparseable value would add noise, not signal.
    """
    try:
        parsed = date.fromisoformat(value)
    except ValueError:
        report.penalize("invoice_date", 0.2, f"date {value!r} is not ISO 8601 (YYYY-MM-DD)")
        return
    tokens = _date_tokens(parsed, text)
    if tokens:
        report.provenance["invoice_date"] = [ProvenanceSpan(start=tokens[0].start(), end=tokens[0].end())]
        _check_date_role(parsed, value, text, report)
        _check_date_order(parsed, value, text, report)
    else:
        report.penalize("invoice_date", 0.3, f"date {value!r} not found in source text")


def run_heuristics(text: str, data: InvoiceData) -> HeuristicReport:
    """Compute deterministic per-field verification factors."""
    report = HeuristicReport()
    norm_text: str | None = None  # folded on first need: most docs never need it

    for field in EXTRACTION_FIELDS:
        value = getattr(data, field)
        if value is None:
            # An explicit null total beside a labelled one is an omission, not an
            # abstention; an omitted key (partial-data validate) stays unchecked.
            if field == "total" and field in data.model_fields_set:
                if labelled := _labelled_amounts(text, field):
                    shown = ", ".join(f"{v:.2f}" for v in labelled)
                    report.penalize(field, 0.3, f"source labels total as {shown}, extraction left it null")
            elif field == "invoice_date" and field in data.model_fields_set:
                if shown_date := _labelled_invoice_date(text):
                    report.penalize(
                        field, 0.3, f"source labels the invoice date as {shown_date!r}, extraction left it null"
                    )
            continue
        report.provenance[field] = []  # once per committed field, so no check can forget it

        if field == "currency" and not _CURRENCY_CODE_RE.fullmatch(str(value)):
            # A malformed code is worse than an ungrounded one, so it gets one
            # reason and no grounding: "$" being in the source proves nothing.
            report.penalize(field, 0.2, f"currency {value!r} is not an ISO 4217 code (3 uppercase letters)")
            continue

        if field in _TEXT_GROUNDED_FIELDS:
            span = _find_text_span(str(value), text)
            if span is None and field == "currency":
                span = _find_currency_name_span(str(value), text)
            if span is not None:
                report.provenance[field] = [span]
                if field == "vendor_name":
                    _check_party_role(str(value), text, report)
                elif field == "invoice_number":
                    _check_identifier_role(str(value), text, report)
            else:
                norm_text = _normalize(text) if norm_text is None else norm_text
                if _normalize(str(value)) not in norm_text:
                    report.penalize(field, 0.25, f"value {value!r} not found in source text")

        if field in _NUMERIC_FIELDS:
            span = _find_number_span(float(value), text)
            if span is not None:
                report.provenance[field] = [span]
                # Only a found amount gets the role check, so an ungrounded one
                # keeps its single, clearer "not found" reason.
                _check_amount_role(field, float(value), text, report)
            else:
                report.penalize(field, 0.35, f"amount {value} not found in source text")

        if field == "invoice_date":
            _check_date(str(value), text, report)

    # Arithmetic reconciliation: total should equal subtotal + tax, or subtotal + tax
    # plus the source's labelled adjustments. Accepting either reading only removes
    # false alarms (some layouts fold shipping into the subtotal); it never adds a flag.
    if data.subtotal is not None and data.tax is not None and data.total is not None:
        base = data.subtotal + data.tax
        gap = min(abs(base + adj - data.total) for adj in (0.0, _adjustments(text)))
        if gap > _ARITHMETIC_TOLERANCE:
            msg = f"subtotal({data.subtotal}) + tax({data.tax}) != total({data.total})"
            # The total is the most likely culprit; penalize it hard and leave the
            # components to their own grounding/critic signals rather than
            # over-flagging fields that may well be correct.
            report.penalize("total", 0.3, msg)

    _check_tax_rate(data, text, report)
    _check_document_count(text, report)
    return report
