# This README is documentation only; the app never sends it to the model.
#
# Fahdon prompt files
# ===================
# system.txt                 Fahdon's identity, voice, truth rules and form. Sent first on every request.
# dovahzul.txt               The only dragon words Fahdon may use (each confirmed by the game's own data).
# spoilers/<n>_<name>.txt    One rule per spoiler level (0 none, 1 hints, 2 directions, 3 full).
# user_turn.txt              Layout of the player's message: evidence, notes, question, guidance.
# intents/<intent>.txt       "How to answer this one" guidance for each kind of question.
# notes/*.txt                Optional notes added to the player's message.
#
# Conventions
# - Lines starting with '#' are comments and are stripped before sending.
# - Placeholders use ${name}. A missing placeholder value is an error (caught by tests/test_prompts.py).
# - Keep system.txt short (under ~700 tokens): every token is paid on every question, and Groq's
#   free tier allows ~8k tokens per minute per model.
# - After editing, run:  python -m pytest tests/test_prompts.py
