"""Chat with Sarge in the terminal. Run train.py first."""
import torch
from tokenizers import Tokenizer

from model import BLOCK_SIZE, GPTLanguageModel


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = Tokenizer.from_file("science_tokenizer.json")
    model = GPTLanguageModel(tokenizer.get_vocab_size(), tokenizer.token_to_id("[PAD]")).to(device)
    model.load_state_dict(torch.load("model.pt", map_location=device))
    model.eval()

    print("Welcome back Captain <3  (type 'exit' to quit)\n")
    while True:
        question = input("You: ").strip()
        if question.lower() == "exit":
            print("Sarge: chal bhak")
            break

        prompt = f"<QUESTION>\n{question}\n<CONTEXT>\n\n<ANSWER>\n"
        input_ids = [tokenizer.token_to_id("[BOS]")] + tokenizer.encode(prompt).ids
        input_ids = input_ids[-BLOCK_SIZE:]
        context = torch.tensor([input_ids], device=device)

        output = model.generate(context, 48, tokenizer.token_to_id("[EOS]"))
        answer = tokenizer.decode(output[0].tolist()[len(input_ids):]).strip()
        print("Sarge:", answer or "(no answer)", "\n")


if __name__ == "__main__":
    main()
