from prelude import *
from problems.base_problem import BaseProblem, ModelBenchmark
from utils import Recorder
from pathlib import Path

TEXT_FILE = Path("data/shakespeare.txt")

class LanguageModelProblem(BaseProblem):
    def __init__(self) -> None:
        super().__init__()
        self.data = None
        self.vocab_size = 0
        self.char_to_ix = {}
        self.ix_to_char = {}
        self.seq_length = 32

    def __str__(self):
        return "LanguageModelProblem"

    def load(self):
        if TEXT_FILE.exists():
            text = TEXT_FILE.read_text()
        else:
            import requests
            url = "https://raw.githubusercontent.com/cobanov/shakespeare-dataset/refs/heads/main/text/hamlet_TXT_FolgerShakespeare.txt"
            text = requests.get(url).text
            TEXT_FILE.write_text(text)

        chars = sorted(list(set(text)))
        self.vocab_size = len(chars)
        self.char_to_ix = { ch:i for i,ch in enumerate(chars) }
        self.ix_to_char = { i:ch for i,ch in enumerate(chars) }
        self.data = torch.tensor([self.char_to_ix[ch] for ch in text], dtype=torch.long)

    def unload(self):
        self.data = None

    def get_models(self) -> list[ModelBenchmark]:
        class RNNModel(nn.Module):
            def __init__(self, vocab_size, embedding_dim, hidden_dim):
                super().__init__()
                self.embeddings = nn.Embedding(vocab_size, embedding_dim)
                self.rnn = nn.RNN(embedding_dim, hidden_dim, batch_first=True)
                self.linear = nn.Linear(hidden_dim, vocab_size)

            def forward(self, x):
                embeds = self.embeddings(x)
                out, _ = self.rnn(embeds)
                out = self.linear(out)
                return out.transpose(1, 2)

        class TransformerModel(nn.Module):
            def __init__(self, vocab_size, embedding_dim, nhead, num_layers):
                super().__init__()
                self.embedding = nn.Embedding(vocab_size, embedding_dim)
                self.pos_encoder = nn.Parameter(torch.randn(1, 100, embedding_dim)) # Max seq len 100
                encoder_layers = nn.TransformerEncoderLayer(embedding_dim, nhead, batch_first=True)
                self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers)
                self.decoder = nn.Linear(embedding_dim, vocab_size)

            def forward(self, x):
                seq_len = x.size(1)
                x = self.embedding(x) + self.pos_encoder[:, :seq_len, :]
                mask = nn.Transformer.generate_square_subsequent_mask(seq_len).to(x.device)
                output = self.transformer_encoder(x, mask=mask)
                output = self.decoder(output)
                return output.transpose(1, 2)

        return [
            ModelBenchmark(lambda: RNNModel(self.vocab_size, 32, 64), 1000, "RNN_Small"),
            ModelBenchmark(lambda: TransformerModel(self.vocab_size, 32, 4, 2), 1000, "Transformer_Small"),
        ]

    def train(self, model, optim: torch.optim.Optimizer, recorder: Recorder):
        device = next(model.parameters()).device
        data = self.data.to(device)
        batch_size = 32

        while True:
            idxs = torch.randint(0, len(data) - self.seq_length - 1, (batch_size,), device=device)

            x_batch = torch.stack([data[i:i+self.seq_length] for i in idxs])
            y_batch = torch.stack([data[i+1:i+self.seq_length+1] for i in idxs])

            output = model(x_batch)
            loss = F.cross_entropy(output, y_batch)

            recorder.record("loss", loss)
            loss.backward()
            yield loss
            optim.step()
            optim.zero_grad()

    @torch.no_grad()
    def test(self, model, recorder: Recorder) -> torch.Tensor:
        device = next(model.parameters()).device
        data = self.data.to(device)

        start_idx = len(data) - 1000 if len(data) > 1000 else 0
        x = data[start_idx:start_idx+self.seq_length].unsqueeze(0)
        y = data[start_idx+1:start_idx+self.seq_length+1].unsqueeze(0)

        output = model(x)
        loss = F.cross_entropy(output, y)
        return loss
