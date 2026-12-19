# Experiment Overview

## swebench_verified_qwen25_7b

Can a 7B open model find where a real GitHub issue has to be fixed? Each
SWE-bench Verified issue comes with its report, the failing test that marks
it, and the repository as it was when the issue was filed; the system names
the functions the fix will edit. The experiment establishes how well the
functions and files are found at the same time as how few wrong ones are
returned: recall and precision enter every headline number, so a method can
only improve by being more accurate, not by being broader. Scores are averaged
over 318 hidden test issues from 12 repositories (102 further issues form the
visible dev slice), and every method answers exactly the same issues, so two
methods can be compared issue by issue. The paper's own Qwen2.5-7B numbers on
the full benchmark, and those of the systems it compares with, are kept for
reference.
