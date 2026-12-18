
from detector import analyze_text

samples = {
    "Human-style sample": """
    Last week our teacher explained the concept of
    artificial intelligence. I found the practical
    demonstration interesting because it helped me
    understand how machines process information.
    I also had some difficulty understanding the
    mathematical part, so I revised it later.
    """ * 8,

    "Formal academic sample": """
    Artificial intelligence is an important field
    of computer science that focuses on developing
    systems capable of performing tasks that
    traditionally require human intelligence.
    Machine learning enables computers to identify
    patterns in data and improve their performance.
    """ * 8,

    "Conversational sample": """
    I think technology has changed the way we learn.
    Earlier, students mostly depended on books and
    classroom explanations. Now we can use digital
    tools to understand difficult topics. However,
    I believe practical learning is still important.
    """ * 8
}

for name, text in samples.items():

    print("\n==============================")
    print(name)
    print("==============================")

    result = analyze_text(text)

    for key, value in result.items():
        print(f"{key}: {value}")
