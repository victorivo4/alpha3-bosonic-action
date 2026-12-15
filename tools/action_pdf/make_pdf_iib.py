"""Every term of the type IIB bosonic alpha'^3 action (tree level, 4 to 8 fields) as a readable PDF.

    python3 make_pdf_iib.py action/iib/sectors OUT.pdf [--only 4,5,6] [--part k/m] [--limit N]

Reads the sector files action/iib/sectors/<n>-fields/<sector>.tsv.gz (format: action/iib/FORMAT.md) and prints every
term with its exact coefficient. --only prints the given numbers of fields only (the repository splits the PDF by
number of fields to keep each file small, and the eight-field
sectors in two parts with --part 1/2 and --part 2/2).
"""
import argparse
import collections
import glob
import gzip
import math
import os
import re
from fractions import Fraction

from reportlab.lib.pagesizes import A4, landscape
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

ap = argparse.ArgumentParser()
ap.add_argument('sectors'); ap.add_argument('out')
ap.add_argument('--limit', type=int, default=0, help='terms, for a test run')
ap.add_argument('--only', default=None, help='comma list of numbers of fields to print')
ap.add_argument('--part', default=None, help='k/m: print only the k-th of m consecutive parts (split by sector)')
A = ap.parse_args()

D = '/usr/share/fonts/truetype/dejavu/'
pdfmetrics.registerFont(TTFont('S', D + 'DejaVuSerif.ttf'))
pdfmetrics.registerFont(TTFont('SI', D + 'DejaVuSerif-Italic.ttf'))
pdfmetrics.registerFont(TTFont('SB', D + 'DejaVuSerif-Bold.ttf'))
pdfmetrics.registerFont(TTFont('M', D + 'DejaVuSansMono.ttf'))

SYM = {'P': ('P', 'i'), 'Pb': ('P', 'b'), 'G': ('G', 'i'), 'Gb': ('G', 'b'), 'F5': ('F', 'i'),
       'R': ('R', 'i'), 'C': ('C', 'i')}
LET = 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'
MINUS = '\u2212'
GQ = collections.namedtuple('GQ', 're im')
CLS = {'sum': 'the sector\u2019s Lagrangian is the sum of the listed terms'}
TOK = re.compile(r'^(Pb|Gb|F5|R|C|P|G)\[([0-9,]*)\]\(([0-9,]*)\)$')


def labels(s):
    return [int(x) for x in s.split(',')] if s else []


def load():
    tabs, zeros = [], 0
    keep = {int(x) for x in A.only.split(',')} if A.only else None
    for path in sorted(glob.glob(os.path.join(A.sectors, '*-fields', '*.tsv.gz'))):
        n = int(os.path.basename(os.path.dirname(path)).split('-')[0])
        if keep and n not in keep:
            continue
        sector = os.path.basename(path)[:-len('.tsv.gz')]
        groups = collections.OrderedDict()
        with gzip.open(path, 'rt') as f:
            rows = [l.rstrip('\n').split('\t') for l in f if not l.startswith('#')][1:]
        for source, k, re_, im, mono, eps in rows:
            c = GQ(Fraction(re_), Fraction(im))
            if c.re == 0 and c.im == 0:
                zeros += 1
                continue
            parts = []
            for tok in mono.split():
                m = TOK.match(tok)
                assert m, (path, tok)
                parts.append((m.group(1), labels(m.group(2)), labels(m.group(3))))
            e = None if eps == '-' else labels(eps)
            src = source
            groups.setdefault(('odd' if e else 'even', src), []).append((c, parts, e))
        for (parity, src), ts in groups.items():
            tabs.append(dict(n=n, sector=sector, parity=parity, source='list: ' + src, cls='sum', terms=ts, note='', zeros=0))
    tabs.sort(key=lambda t: (t['n'], t['sector'], t['parity'] != 'even', t['source']))
    if A.part:
        k, m = (int(x) for x in A.part.split('/'))
        secs = sorted({(t['n'], t['sector']) for t in tabs})
        size = collections.Counter()
        for t in tabs:
            size[(t['n'], t['sector'])] += len(t['terms'])
        total, acc, cut = sum(size.values()), 0, {}
        for sct in secs:
            cut[sct] = min(m, 1 + int(m * acc / total))
            acc += size[sct]
        tabs = [t for t in tabs if cut[(t['n'], t['sector'])] == k]
    return tabs, zeros


def q(x):
    x = abs(x)
    return str(x.numerator) if x.denominator == 1 else f'{x.numerator}/{x.denominator}'


def fmt(c):
    re, im = c.re, c.im
    if im == 0:
        return (MINUS + ' ' if re < 0 else '+ ') + q(re)
    if re == 0:
        return (MINUS + ' ' if im < 0 else '+ ') + q(im) + ' i'
    return '+ (' + ('' if re > 0 else MINUS) + q(re) + (' + ' if im > 0 else ' ' + MINUS + ' ') + q(im) + ' i)'


def mono_runs(parts, eps):
    """[(text, kind)]: kinds 'n' normal, 'i' italic symbol, 'b' barred italic symbol, 's' subscript, 'u' superscript."""
    lab = {}
    L = lambda xs: ''.join(LET[lab.setdefault(x, len(lab))] for x in xs)
    out = []
    if eps:
        out += [('ε', 'i'), (L(eps), 'u'), (' ', 'n')]
    for f, d, i in parts:
        if d:
            out += [('∇', 'n'), (L(d), 's')]
        s, k = SYM[f]
        out.append((s, k))
        if i:
            out.append((L(i), 's'))
        out.append((' ', 'n'))
    return out


FS = 6.4              # font size
LH = 8.2              # line height
FD = 5.0              # digits of long coefficients (mono)
LD = 6.2              # line height of wrapped coefficient lines
W, H = landscape(A4)
M = 30
USABLE = W - 2 * M - 6
FONT = {'n': ('S', 1.0, 0.0), 'i': ('SI', 1.0, 0.0), 'b': ('SI', 1.0, 0.0), 's': ('SI', 0.72, -1.6),
        'u': ('SI', 0.72, 1.4), 'd': ('M', FD / FS, 0.0)}


def rwidth(text, kind):
    f, sc, _ = FONT[kind]
    return pdfmetrics.stringWidth(text, f, FS * sc)


def width(rs):
    return sum(rwidth(t, k) for t, k in rs)


class Doc:
    def __init__(self, out):
        self.c = canvas.Canvas(out, pagesize=(W, H), pageCompression=1)
        self.page = 1
        self.y = None
        self.head = ''

    def header(self):
        c = self.c
        c.setFont('S', 7); c.setFillGray(0.45)
        c.drawString(M, H - 18, self.head); c.drawRightString(W - M, H - 18, f'page {self.page}')
        c.setFillGray(0)

    def new_page(self, head=None):
        if head is not None:
            self.head = head
        self.c.showPage(); self.page += 1
        self.header(); self.y = H - 36

    def need(self, h, head):
        if self.y is None or self.y - h < M:
            self.new_page(head)

    def draw(self, rs, x, y):
        c = self.c
        to = c.beginText(x, y)
        bars = []
        for text, kind in rs:
            f, sc, rise = FONT[kind]
            to.setFont(f, FS * sc)
            if rise:
                to.setRise(rise)
            if kind == 'b':
                x0 = to.getX()
                to.textOut(text)
                bars.append((x0, rwidth(text, kind)))
                to.setTextRenderMode(3); to.textOut('̄'); to.setTextRenderMode(0)   # invisible: P̄ in text
            else:
                to.textOut(text)
            if rise:
                to.setRise(0)
        c.drawText(to)
        if bars:
            c.setLineWidth(0.4)
            for x0, w in bars:
                c.line(x0 + 0.22 * FS, y + 0.80 * FS, x0 + w + 0.06 * FS, y + 0.80 * FS)


def wrap_digits(s, avail):
    """split string s (mono digits) into chunks: first fits `avail`, the rest fit USABLE - 14."""
    cw = pdfmetrics.stringWidth('0', 'M', FD)
    out, first = [], int(avail // cw)
    rest = int((USABLE - 14) // cw)
    while s:
        k = first if not out else rest
        out.append(s[:k]); s = s[k:]
    return out


def render(tabs, empty, stats, limit):
    doc = Doc(A.out)
    c = doc.c
    c.setTitle('The type IIB α′³ action (bosonic, tree level), term by term')
    title_pages(doc, stats, empty)
    index = []
    done = 0
    cur_n = None
    per = stats['per']
    for tb in tabs:
        if limit and done >= limit:
            break
        n = tb['n']
        terms = tb['terms']
        coeffs = [t[0] for t in terms]
        red = [fmt(x) for x in coeffs]
        mono = [mono_runs(p, e) for _, p, e in terms]
        mw = [width(m) for m in mono]
        rw = [rwidth(s + '  ', 'n') for s in red]
        wide = max(a + b for a, b in zip(rw, mw)) > USABLE / 2 - 14
        Dcom = None
        if wide:
            den = 1
            for x in coeffs:
                for v in (x.re, x.im):
                    den = den * v.denominator // math.gcd(den, v.denominator)
            com = [fmt(GQ(x.re * den, x.im * den)) for x in coeffs]
            if den > 1 and sum(map(len, com)) + len(str(den)) < 0.7 * sum(map(len, red)):
                Dcom, red = den, com
        title = f'{tb["sector"]}   ({tb["parity"]}, {len(terms):,} terms)'
        head = f'{n} fields   {tb["sector"]} ({tb["parity"]})'
        doc.need(4 * LH, head)
        doc.head = head
        if n != cur_n:
            cur_n = n
            doc.need(6 * LH, head)
            c.setFont('SB', 13)
            c.drawString(M, doc.y, f'{n} fields: {per[n]["terms"]:,} terms in {per[n]["tables"]} tables '
                                   f'({per[n]["sectors"]} sectors with terms)')
            doc.y -= 2 * LH
        start = doc.page
        c.setFont('SB', 8); c.drawString(M, doc.y, title); doc.y -= 1.2 * LH
        c.setFont('S', 6.4); c.setFillGray(0.3)
        for line in info_lines(tb):
            doc.need(LH, head)
            c.drawString(M + 6, doc.y, line); doc.y -= 0.95 * LH
        c.setFillGray(0)
        if Dcom is not None:
            pre = f'Every coefficient in this table = (integer shown) / D, with D ({len(str(Dcom))} digits) = '
            c.setFont('S', 6.4)
            pw = pdfmetrics.stringWidth(pre, 'S', 6.4)
            chunks = wrap_digits(str(Dcom), USABLE - 6 - pw)
            doc.need(LD * (1 + len(chunks)), head)
            c.drawString(M + 6, doc.y, pre)
            for k, ch in enumerate(chunks):
                if doc.y < M:
                    doc.new_page(head + ', continued')
                c.setFont('M', FD); c.drawString(M + 6 + (pw if k == 0 else 14), doc.y, ch); doc.y -= LD
            doc.y -= 0.3 * LH
        if Dcom is not None:
            doc.head = head + f', continued   (coefficients ÷ D, D at the start of this table, page {start})'
        else:
            doc.head = head + ', continued'
        if not wide:
            rs = [[(s + '  ', 'n')] + m for s, m in zip(red, mono)]
            maxw = max(width(r) for r in rs)
            ncol = max(1, min(5, int(USABLE // (maxw + 14))))
            colw = USABLE / ncol
            for i in range(0, len(rs), ncol):
                if doc.y < M:
                    doc.new_page()
                for k, r in enumerate(rs[i:i + ncol]):
                    doc.draw(r, M + 6 + k * colw, doc.y)
                    done += 1
                doc.y -= LH
                if limit and done >= limit:
                    break
        else:
            for s, m in zip(red, mono):
                # coefficient wrapped in mono digits, then the monomial (same line if it fits)
                sw = pdfmetrics.stringWidth(s, 'M', FD)
                mwid = width(m)
                if sw + 8 + mwid <= USABLE:
                    lines = [[(s + '  ', 'd')] + m]
                else:
                    chunks = wrap_digits(s, USABLE)
                    lines = [[(ch, 'd')] for ch in chunks]
                    lw = pdfmetrics.stringWidth(chunks[-1], 'M', FD) + (14 if len(chunks) > 1 else 0)
                    if lw + 8 + mwid <= USABLE:
                        lines[-1] = lines[-1] + [('  ', 'n')] + m
                    else:
                        lines.append(m)
                for k, ln in enumerate(lines):
                    if doc.y < M:
                        doc.new_page()
                    doc.draw(ln, M + 6 + (0 if k == 0 else 14), doc.y)
                    doc.y -= LD if k + 1 < len(lines) else LH
                done += 1
                if limit and done >= limit:
                    break
        doc.y -= 0.6 * LH
        index.append(dict(n=n, sector=tb['sector'], parity=tb['parity'], source=tb['source'], cls=tb['cls'],
                          terms=len(terms), page_start=start, page_end=doc.page, common_den=Dcom is not None))
    c.showPage(); c.save()
    return done, doc.page, index


def info_lines(tb):
    out = [tb['source'], 'class: ' + CLS[tb['cls']] + (f'; {tb["zeros"]} zero coefficients not shown'
                                                       if tb['zeros'] else '')]
    if tb['note']:
        out.append('note: ' + tb['note'])
    return out


def title_pages(doc, st, empty):
    c = doc.c
    y = H - 60
    def line(s, font='S', size=10, dy=13.5, x=M + 20):
        nonlocal y
        c.setFont(font, size); c.drawString(x, y, s); y -= dy
    line('The type IIB α′³ action (bosonic, tree level), term by term', 'SB', 20, 26)
    fl = sorted(st['per'])
    rng = f'{fl[0]} to {fl[-1]} fields' if len(fl) > 1 else f'{fl[0]} fields'
    pt = f' (part {A.part} of the {rng} sectors, split by sector name)' if A.part else ''
    line(f'{rng[0].upper() + rng[1:]}{pt}: {st["total"]:,} nonzero terms in {st["tables"]:,} tables '
         f'(one per sector, parity and term list), exact coefficients.', size=11, dy=15)
    y -= 6
    c.setFont('SB', 10.5)
    xs = [M + 20, M + 90, M + 170, M + 260, M + 350]
    for x, s in zip(xs, ['fields', 'sectors', 'tables', 'terms', 'source']):
        c.drawString(x, y, s)
    y -= 14
    for n in sorted(st['per']):
        p = st['per'][n]
        c.setFont('S', 10)
        c.drawString(xs[0], y, f'{n}'); c.drawRightString(xs[1] + 30, y, f'{p["sectors"]}')
        c.drawRightString(xs[2] + 25, y, f'{p["tables"]}'); c.drawRightString(xs[3] + 35, y, f'{p["terms"]:,}')
        c.drawString(xs[4], y, p['what']); y -= 13
    c.setFont('SB', 10)
    c.drawString(xs[0], y, 'all'); c.drawRightString(xs[1] + 30, y, f'{st["sectors"]}')
    c.drawRightString(xs[2] + 25, y, f'{st["tables"]}'); c.drawRightString(xs[3] + 35, y, f'{st["total"]:,}')
    y -= 20
    for s in st['source_lines']:
        line(s, size=8.6, dy=11.2)
    y -= 6
    line('How the coefficients were determined', 'SB', 10.5, 14)
    for s in st['status_lines']:
        line(s, size=8.6, dy=11.2)
    doc.header()
    c.showPage(); doc.page += 1
    y = H - 50
    line('Notation and conventions', 'SB', 10.5, 14)
    for s in st['notation_lines']:
        line(s, size=8.6, dy=11.2)
    y -= 6
    line('Special handling', 'SB', 10.5, 14)
    for s in st['special_lines']:
        line(s, size=8.6, dy=11.2)
    doc.head = 'About this document'
    doc.header()
    doc.y = None




def main():
    tabs, zeros = load()
    per = {}
    for n in sorted({t['n'] for t in tabs}):
        ts = [t for t in tabs if t['n'] == n]
        per[n] = dict(tables=len(ts), terms=sum(len(t['terms']) for t in ts),
                      sectors=len({t['sector'] for t in ts}), what='action/iib/sectors/%d-fields' % n)
    st = dict(per=per, total=sum(len(t['terms']) for t in tabs), tables=len(tabs),
              sectors=len({(t['n'], t['sector']) for t in tabs}))
    st['source_lines'] = SOURCE_LINES
    st['status_lines'] = STATUS_LINES
    st['notation_lines'] = NOTATION_LINES
    st['special_lines'] = SPECIAL_LINES
    for n in per:
        print(n, per[n])
    done, pages, index = render(tabs, [], st, A.limit)
    print(f'{done} terms, {pages} pages, {os.path.getsize(A.out) / 1e6:.1f} MB')


SOURCE_LINES = [
    'Source: action/iib/sectors of github.com/victorivo4/alpha3-bosonic-action (one file per sector and number of fields),',
    '      printed by tools/action_pdf/make_pdf_iib.py. The F5^8 part of W(C,T), which the repository gives as a tensor contraction',
    '      (action/iib/README.md, F5x8_WCT_macros_degree4.json), is not printed term by term.',
]
STATUS_LINES = [
    'Every coefficient is exact, in the field-redefinition scheme of the paper (scheme U of CONVENTIONS.md). The action was determined by two independent methods, T-duality from',
    '      the IIA action and the IIB tree-level string amplitudes, 4 to 8 fields; they agree in every class (checks/README.md).',
]
NOTATION_LINES = [
    'Fields (as in the paper; conventions/CONVENTIONS.md \u00a73.1): P = i d\u03c4/(2\u03c4\u2082), G = (F3 \u2212 \u03c4 H)/\u221a\u03c4\u2082, \u03c4 = C0 + i e^(\u2212\u03c6), H = dB, F3 = dC2;',
    '      P\u0304, G\u0304 their conjugates (drawn with an overbar);',
    '      F = F5, the self-dual five-form; R = Riemann tensor of the Einstein metric g_E = e^(\u2212\u03c6/2) g_str; C = Weyl tensor (only in the W(C,T) pieces).',
    'Derivative indices: repeated covariant derivatives D = \u2207 \u2212 iqQ, outermost first, with Q = \u2212e^\u03c6 dC0/2, charges q(P) = 2, q(G) = 1.',
    '      \u03b5 is the Levi-Civita tensor (action/iib/FORMAT.md).',
    'Indices are lower letters a-z, then A-Z; every repeated letter is contracted with the Einstein metric. Each entry is one term: its coefficient, then the monomial.',
    'The value of a term is its coefficient (re + i im, with i written explicitly) times the contraction. L is the sum of all terms plus the F5^8 part of W(C,T),',
    '      and enters the Lorentzian action as S \u2283 (1/2\u03ba\u00b2) \u222b d^10x \u221a(\u2212g_E) (\u03b3/768) e^(\u22123\u03c6/2) L, \u03b3 = \u03b6(3)\u03b1\u2032\u00b3/8; its part with only g and F5 is 768 Re W(C,T).',
    'Tables with very long coefficients give one common denominator D at the table start; their entries are then integers N, and the coefficient is N/D.',
    'Order: by number of fields, then by sector (file name; h stands for R or C), even parity before odd (odd = one \u03b5), then by term list (source label, FORMAT.md).',
]
SPECIAL_LINES = [
    'Terms with coefficient 0 are not printed.',
]

main()
