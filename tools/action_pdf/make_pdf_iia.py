"""Every term of the IIA alpha'^3 sector tables in one readable PDF.

    python3 make_pdf_iia.py c7  action/iia/c7/tables  out.pdf [limit]   # the off-shell form
    python3 make_pdf_iia.py c10 action/iia/c10/tables out.pdf [limit]   # the on-shell form

<tables dir> holds the <sector>.<parity>.json(.gz) files. Notation follows conventions/CONVENTIONS.md: F_ab is F2 and F_abcd is F4 (told apart by their number of indices), phi appears only
differentiated, derivative labels outermost first. The optional limit stops after that many terms (test runs).
"""
import collections, glob, gzip, json, os, re, sys
from reportlab.lib.pagesizes import A4, landscape
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

KIND, TAB, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
LIMIT = int(sys.argv[4]) if len(sys.argv) > 4 else 0
assert KIND in ('c7', 'c10'), KIND

D = '/usr/share/fonts/truetype/dejavu/'
pdfmetrics.registerFont(TTFont('S', D + 'DejaVuSerif.ttf'))
pdfmetrics.registerFont(TTFont('SI', D + 'DejaVuSerif-Italic.ttf'))
pdfmetrics.registerFont(TTFont('SB', D + 'DejaVuSerif-Bold.ttf'))

LET = 'abcdefghijklmnopqrstuvwxyz'
SYM = {'R': 'R', 'H': 'H', 'F2': 'F', 'F4': 'F', 'P': 'φ'}     # F_ab = F2, F_abcd = F4
RANK = {'R': 4, 'H': 3, 'F2': 2, 'F4': 4, 'P': 0}


def plural(k, word):
    return word if k == 1 else word + 's'


def fields(n):
    return f'{n} {plural(n, "field")}'


def nfields(sector):
    return sum(int(t.split('x')[1]) if 'x' in t else 1 for t in sector.split('_'))


def load():
    tabs, nfiles = [], 0
    gz = set(glob.glob(os.path.join(TAB, '*.json.gz')))
    files = sorted(gz) + sorted(f for f in glob.glob(os.path.join(TAB, '*.json')) if f + '.gz' not in gz)
    for f in files:
        d = json.load(gzip.open(f) if f.endswith('.gz') else open(f))
        nfiles += 1
        d['terms'] = [t for t in d['terms'] if t['c'][0] != 0]        # the tables also list the zero coefficients
        for t in d['terms']:
            assert t['c'][1] > 0, (f, t['c'])
            for field, der, form in t['m']:
                assert len(form) == RANK[field], (f, field, form)      # F2/F4 are told apart by index count
        if d['terms']:
            tabs.append((nfields(d['sector']), d['sector'], d['parity'], d['terms']))
    tabs.sort(key=lambda t: (t[0], t[1], t[2]))
    return tabs, nfiles


def runs(t):
    """[(text, kind)] with kind 'n' normal, 'i' italic symbol, 's' subscript."""
    num, den = t['c']
    out = [(('− ' if num < 0 else '+ ') + (f'{abs(num)}/{den}' if den != 1 else str(abs(num))) + '  ', 'n')]
    if t.get('eps'):
        out += [('ε', 'i'), (''.join(LET[i] for i in t['eps']), 's'), (' ', 'n')]
    for field, der, form in t['m']:
        if der:
            out += [('∇', 'n'), (''.join(LET[i] for i in der), 's')]
        out.append((SYM[field], 'i'))
        if form:
            out.append((''.join(LET[i] for i in form), 's'))
        out.append((' ', 'n'))
    return out


FS = 6.4              # font size
LH = 8.2              # line height
W, H = landscape(A4)
M = 30


def title_lines(total, ntab, nfiles):
    repo = 'github.com/victorivo4/alpha3-bosonic-action'
    if KIND == 'c7':
        title = 'The IIA α′³ action, off-shell form, term by term'
        meta = title
        body = [
            f'All {total:,} nonzero coefficients of the off-shell form of the tree-level IIA α′³ action, with 1 to 8 fields: '
            f'{nfiles} sector tables, {ntab} of them with nonzero terms. Each table is a basis of the monomials of its sector '
            'modulo the symmetries of the letters, the Bianchi identities of R, H and F_{2} (not dF_{4} = H∧F_{2}) and the identities of ten dimensions; '
            'the derivatives are not commuted. The coefficients are exact rational numbers.',
            f'Source: action/iia/c7/tables of {repo}, printed by tools/action_pdf/make_pdf_iia.py.',
        ]
    else:
        title = 'The IIA α′³ action, on-shell form, term by term'
        meta = title
        body = [
            f'All {total:,} nonzero coefficients of the on-shell form of the tree-level IIA α′³ action, with 4 to 8 fields '
            f'(every table with one to three fields is empty): {nfiles} sector tables, {ntab} of them with nonzero terms. '
            'Each table is a basis of the monomials of its sector modulo total derivatives, the two-derivative field equations '
            'with dF_{4} = H∧F_{2}, commutators of covariant derivatives, the Bianchi identities and the identities of ten '
            'dimensions. On a solution of the two-derivative equations it differs from the off-shell form by a total derivative. '
            'The coefficients are exact rational numbers.',
            f'Source: action/iia/c10/tables of {repo}, printed by tools/action_pdf/make_pdf_iia.py.',
        ]
    notation = [
        'Normalization (Lorentzian action; conventions/CONVENTIONS.md): ΔS = ζ(3) α′^{3} / (384 · 2κ_{10}^{2}) ∫ d^{10}x √|h| ρ^{−2} J_{8}, '
        'with h = e^{−2φ/3} g_{str}, ρ = e^{2φ/3}. The tables give J_{8} as a local density in terms of h'
        + (' (on shell and up to total derivatives)' if KIND == 'c10' else '') + ', '
        'written at a point where ρ = 1; a monomial with n(F_{2}) two-forms and n(H) three-forms carries the implicit factor '
        'ρ^{n(F2)−n(H)}.',
        'Fields (conventions/CONVENTIONS.md of the repository): φ the dilaton, always differentiated; H = dB_{2} the NS-NS 3-form; '
        'F_{ab} = F_{2} = dC_{1} the RR 2-form and F_{abcd} = F_{4} = dC_{3} + B_{2}∧F_{2} the RR 4-form (one letter F; the number '
        'of indices tells which); R_{abcd} the Riemann tensor of h, with [∇_{a}, ∇_{b}] V^{c} = R^{c}_{dab} V^{d} and R > 0 on round spheres.',
        '∇ is the Levi-Civita derivative of h. ∇ with several indices is the ordered product, leftmost outermost: '
        '∇_{ab}X = ∇_{a}∇_{b}X (the stored order, not symmetrized). ε is the Levi-Civita tensor, ε_{0…9} = +1 in an oriented '
        'h-orthonormal frame with time first, Lorentzian signature (−,+,…,+); it occurs in the odd-parity sectors.',
        'All indices are written down, as lower letters a, b, c, …; every letter occurs twice and is contracted with h^{−1}. '
        'Each entry is one term: its rational coefficient, then the monomial. Terms are grouped by number of fields, then by sector '
        '(letters R, H, F2, F4, P = ∇φ; x<k> for k copies) and parity.',
    ]
    return title, meta, body, notation


TOK = re.compile(r'(_\{[^}]*\}|\^\{[^}]*\})')


def pieces(word, size):
    """A word with _{...} and ^{...} markup as [(text, font size, rise)]."""
    out = []
    for p in TOK.split(word):
        if not p:
            continue
        if p[0] in '_^' and p[1:2] == '{':
            out.append((p[2:-1], size * 0.7, -0.25 * size if p[0] == '_' else 0.4 * size))
        else:
            out.append((p, size, 0))
    return out


def pwidth(ps, font):
    return sum(pdfmetrics.stringWidth(t, font, s) for t, s, r in ps)


def wrap(text, font, size, width):
    """Lines of words (each a list of pieces) that fit in width."""
    space = pdfmetrics.stringWidth(' ', font, size)
    lines, line, w = [], [], 0.0
    for word in text.split(' '):
        ps = pieces(word, size); ww = pwidth(ps, font)
        if line and w + space + ww > width:
            lines.append(line); line, w = [], 0.0
        w += (space if line else 0) + ww
        line.append(ps)
    lines.append(line)
    return lines


def draw_line(c, words, font, size, x, y):
    to = c.beginText(x, y)
    for k, ps in enumerate(words):
        if k:
            to.setFont(font, size); to.setRise(0); to.textOut(' ')
        for t, s, r in ps:
            to.setFont(font, s); to.setRise(r); to.textOut(t)
        to.setRise(0)
    c.drawText(to)


def main():
    tabs, nfiles = load()
    total = sum(len(t[3]) for t in tabs)
    per = collections.Counter(); per_t = collections.Counter()
    for n, s, p, terms in tabs:
        per[n] += len(terms); per_t[n] += 1
    title, meta, body, notation = title_lines(total, len(tabs), nfiles)
    c = canvas.Canvas(OUT, pagesize=(W, H), pageCompression=1)
    c.setTitle(meta)
    # title page
    TW = W - 2 * (M + 20)
    y = H - 60
    c.setFont('SB', 20); c.drawString(M + 20, y, title); y -= 26
    for para in body:
        for line in wrap(para, 'S', 10, TW):
            draw_line(c, line, 'S', 10, M + 20, y); y -= 13.5
        y -= 4
    y -= 8
    c.setFont('SB', 10.5); c.drawString(M + 20, y, 'Fields'); c.drawRightString(M + 190, y, 'tables'); c.drawRightString(M + 330, y, 'terms'); y -= 15
    c.setFont('S', 10.5)
    for n in sorted(per):
        c.drawString(M + 20, y, f'{n:>2}'); c.drawRightString(M + 190, y, f'{per_t[n]}'); c.drawRightString(M + 330, y, f'{per[n]:,}'); y -= 13
    c.setFont('SB', 10.5); c.drawString(M + 20, y, 'all'); c.drawRightString(M + 190, y, f'{len(tabs)}'); c.drawRightString(M + 330, y, f'{total:,}'); y -= 22
    for para in notation:
        for line in wrap(para, 'S', 9.5, TW):
            draw_line(c, line, 'S', 9.5, M + 20, y); y -= 13
        y -= 4
    assert y > M, f'title page overflows ({y})'
    c.showPage()

    page = [1]
    def header(title):
        c.setFont('S', 7); c.setFillGray(0.45)
        c.drawString(M, H - 18, title); c.drawRightString(W - M, H - 18, f'page {page[0] + 1}')
        c.setFillGray(0)
    def width(rs):
        w = 0.0
        for text, kind in rs:
            if kind == 's': w += pdfmetrics.stringWidth(text, 'SI', FS * 0.72)
            elif kind == 'i': w += pdfmetrics.stringWidth(text, 'SI', FS)
            else: w += pdfmetrics.stringWidth(text, 'S', FS)
        return w
    def draw(rs, x, y):
        to = c.beginText(x, y)
        for text, kind in rs:
            if kind == 's':
                to.setFont('SI', FS * 0.72); to.setRise(-1.6); to.textOut(text); to.setRise(0)
            elif kind == 'i':
                to.setFont('SI', FS); to.textOut(text)
            else:
                to.setFont('S', FS); to.textOut(text)
        c.drawText(to)
    usable = W - 2 * M - 6
    y = None; cur_n = None; done = 0
    for n, sector, parity, terms in tabs:
        if LIMIT and done >= LIMIT:
            break
        rs = [runs(t) for t in terms]
        maxw = max(width(r) for r in rs)
        assert maxw <= usable, f'{sector} {parity}: a term is wider than the page ({maxw:.0f} > {usable:.0f})'
        ncol = max(1, min(5, int(usable // (maxw + 14))))
        colw = usable / ncol
        if y is None or y < M + (5 if n != cur_n else 3) * LH:
            if y is not None:
                c.showPage(); page[0] += 1
            header(fields(n)); y = H - 36
        if n != cur_n:
            if cur_n is not None and y < H - 36:
                y -= 1.2 * LH                       # room between the last row of a wave and the next wave heading
            cur_n = n
            c.setFont('SB', 13); c.drawString(M, y, f'{fields(n)}: {per[n]:,} {plural(per[n], "term")} in {per_t[n]} sector {plural(per_t[n], "table")}'); y -= 2 * LH
        c.setFont('SB', 8); c.drawString(M, y, f'{sector.replace("_", " ")}   ({parity}, {len(terms):,} {plural(len(terms), "term")})'); y -= 1.4 * LH
        for i in range(0, len(rs), ncol):
            if y < M:
                c.showPage(); page[0] += 1; header(f'{fields(n)}   {sector} ({parity}), continued'); y = H - 36
            for k, r in enumerate(rs[i:i + ncol]):
                draw(r, M + 6 + k * colw, y)
                done += 1
            y -= LH
            if LIMIT and done >= LIMIT:
                break
        y -= 0.6 * LH
    c.showPage(); c.save()
    print(f'{done} terms, {page[0] + 1} pages, {os.path.getsize(OUT) / 1e6:.1f} MB')


main()
