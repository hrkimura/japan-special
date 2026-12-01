import sys, json, re
import xml.etree.ElementTree as ET
ns = {"d": "ddi:codebook:2_5"}
root = ET.parse(sys.argv[1]).getroot()
out = {}
for v in root.iter("{ddi:codebook:2_5}var"):
    name = v.get("name")
    lab = v.find("d:labl", ns)
    cats = {}
    for c in v.findall("d:catgry", ns):
        val = c.find("d:catValu", ns); cl = c.find("d:labl", ns)
        if val is not None and val.text and cl is not None and cl.text:
            cats[val.text.strip()] = cl.text.strip()
    out[name] = {"label": lab.text.strip() if lab is not None and lab.text else "", "cats": cats}
json.dump(out, open(sys.argv[2], "w"), ensure_ascii=False, indent=0)
print(len(out), [k for k in out][:5])
