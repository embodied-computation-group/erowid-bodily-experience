"""Staging and guarded execution of the two paid LLM runs.

Cardiac sentence coding run: sentence-level coding of cardiac-domain sentences.
Experiential ratings run: report-level experiential-dimension ratings, masked and unmasked.

Staging scripts never import the OpenAI client and block outbound sockets.
Only send_batch.py can contact the API, and only with --execute plus
ALLOW_PAID_RUN=1 plus a typed confirmation.
"""
