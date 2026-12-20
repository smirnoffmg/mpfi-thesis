import re
import sys

s = open(sys.argv[1], encoding="utf-8").read()
s = re.sub(r"\A---\n.*?\n---\n", "", s, flags=re.S)
s = re.sub(r"\A\s*# [^\n]*\n", "", s)
s = re.sub(r" Критерий аттестации — \[\[[^\n]*?\]\]\.", "", s)
s = re.sub(r"\[\[[^\]|]*\|([^\]]*)\]\]", r"\1", s)
s = re.sub(r"\[\[([^\]#]*)(#[^\]]*)?\]\]", r"\1", s)
open(sys.argv[2], "w", encoding="utf-8").write(s)
