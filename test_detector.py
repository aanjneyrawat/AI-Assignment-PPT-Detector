
from detector import analyze_text

sample_text = """
Artificial intelligence is transforming many areas of
modern education. Students can use digital tools to
understand difficult concepts, organize information,
and improve their learning process.

However, technology should be used responsibly.
Students must develop their own understanding and
critical thinking skills. Teachers can also use
technology to make classroom activities more effective.

Education should focus on creativity, knowledge,
problem solving, and independent learning.
""" * 8

result = analyze_text(sample_text)

print("\n========== DETECTOR TEST ==========")

for key, value in result.items():
    print(f"{key}: {value}")
