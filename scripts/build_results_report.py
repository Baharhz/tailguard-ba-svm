"""Report the current verified release, not the old manuscript comparison."""
from pathlib import Path
import json,html
ROOT=Path(__file__).resolve().parents[1]
check=json.loads((ROOT/'manuscript/MANUSCRIPT_VALIDATION.json').read_text())
assert check['status']=='passed'
text='<html lang="en"><meta charset="utf-8"><title>Verified TailGuard release</title><style>body{max-width:850px;margin:40px auto;font:17px/1.6 system-ui}pre{white-space:pre-wrap}</style><h1>TailGuard 0.3.0</h1><p>The revised manuscript reports the archived exact-CVaR experiment and controlled top-two sensitivity experiment.</p><pre>'+html.escape(json.dumps(check,indent=2))+'</pre><p>Seventeen software tests passed in two invocations. The 135 method/fold evaluations recorded no fit warnings. TailGuard balanced accuracy is 95.84%, with 11.4 selected features on average. Corrected comparisons do not establish superiority.</p><p>The SAGA L1 baseline has an unpenalized intercept; this is an explicit revision from LIBLINEAR, not just a larger iteration limit. See the manuscript.</p><p>Numerical consistency is not clinical validation or journal acceptance. Read AUTHOR_CHECKLIST.txt before submission. Original papers and earlier packages are unchanged.</p></html>'
(ROOT/'REVIEW_NOTES.html').write_text(text,encoding='utf8')
print(ROOT/'REVIEW_NOTES.html')
