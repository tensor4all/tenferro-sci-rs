"""Convert the Chebyshev tables `erfcx_y100` and `w_im_y100` of xsf's faddeeva.h to the
Rust match arms of `crates/tsci-specials/src/xsf/faddeeva.rs` (#9).

Mechanical: each `case k: { double t = A; return EXPR; }` becomes `k => { let t = A; EXPR }`;
integer literals become f64 literals; coefficient digits are copied verbatim. Run with the
header of the pinned xsf commit and paste the two blocks into the two `match` statements:

    python3 scripts/convert_faddeeva_tables.py /path/to/xsf/include/xsf/faddeeva.h

After an xsf update, diff the output against the arms in faddeeva.rs.
"""
import re, sys
src = open(sys.argv[1]).read()

def extract(fname):
    start = src.index(f"XSF_HOST_DEVICE inline double {fname}(")
    sw = src.index("switch ((int)y100) {", start)
    # find matching brace of the switch
    i = src.index("{", sw); depth = 0
    for j in range(i, len(src)):
        if src[j] == "{": depth += 1
        elif src[j] == "}":
            depth -= 1
            if depth == 0: end = j; break
    return src[i+1:end]

num = re.compile(r'(?<![\w.])(\d+\.\d*(?:[eE][+-]?\d+)?|\d+(?:[eE][+-]?\d+)?)')
def fix_ints(e):
    # a pure integer literal becomes an f64 literal; floats are copied verbatim
    return num.sub(lambda m: m.group(1) + ".0" if m.group(1).isdigit() else m.group(1), e)

def convert(body, fname):
    out = []
    # split on case labels
    parts = re.split(r'\bcase\s+(\d+):', body)
    # parts[0] is prefix; then pairs (label, text)
    pending = []
    for k in range(1, len(parts), 2):
        label = int(parts[k]); text = parts[k+1].strip()
        if text == "":
            pending.append(label); continue
        labels = pending + [label]; pending = []
        assert text.startswith("{") and text.rstrip().endswith("}"), (label, text[:50])
        inner = text[1:text.rstrip().rindex("}")].strip()
        # strip C++ comments
        inner = re.sub(r'//[^\n]*', '', inner)
        stmts = [s.strip() for s in inner.split(";") if s.strip()]
        rs = []
        for s in stmts:
            s = " ".join(s.split())
            if s.startswith("double "):
                lhs, rhs = s[len("double "):].split("=", 1)
                rs.append(f"let {lhs.strip()} = {fix_ints(rhs.strip())};")
            elif s.startswith("return "):
                rs.append(fix_ints(s[len("return "):].strip()))
            else:
                raise SystemExit(f"unexpected statement in case {label}: {s}")
        pat = " | ".join(str(l) for l in labels)
        out.append(f"        {pat} => {{\n" + "".join(f"            {r}\n" for r in rs) + "        }\n")
    return "".join(out)

for fname in ("erfcx_y100", "w_im_y100"):
    body = extract(fname)
    print(f"// ---- {fname}")
    print(convert(body, fname))
