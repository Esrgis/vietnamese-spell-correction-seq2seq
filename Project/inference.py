import torch
import torch.nn as nn
import sentencepiece as spm
import os


# ===== PATH =====
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

SPM_PATH = os.path.join(BASE_DIR, "model", "spm_vi_v3.model")
CKPT_PATH = os.path.join(BASE_DIR, "model", "checkpoint.pt")


# ===== MODEL =====

class Encoder(nn.Module):
    def __init__(self, input_dim, emb_dim, hid_dim, dropout):
        super().__init__()

        self.embedding = nn.Embedding(input_dim, emb_dim)
        self.rnn = nn.GRU(emb_dim, hid_dim, bidirectional=True)
        self.fc = nn.Linear(hid_dim * 2, hid_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src):
        embedded = self.dropout(self.embedding(src))
        outputs, hidden = self.rnn(embedded)

        hidden = torch.tanh(
            self.fc(torch.cat((hidden[-2], hidden[-1]), dim=1))
        )

        return outputs, hidden


class Attention(nn.Module):
    def __init__(self, hid_dim):
        super().__init__()
        self.attn = nn.Linear(hid_dim * 3, hid_dim)
        self.v = nn.Linear(hid_dim, 1, bias=False)

    def forward(self, hidden, encoder_outputs):
        src_len = encoder_outputs.shape[0]

        hidden = hidden.unsqueeze(1).repeat(1, src_len, 1)
        encoder_outputs = encoder_outputs.permute(1, 0, 2)

        energy = torch.tanh(
            self.attn(torch.cat((hidden, encoder_outputs), dim=2))
        )

        attention = self.v(energy).squeeze(2)
        return torch.softmax(attention, dim=1)


class Decoder(nn.Module):
    def __init__(self, output_dim, emb_dim, hid_dim, dropout, attention):
        super().__init__()

        self.attention = attention

        self.embedding = nn.Embedding(output_dim, emb_dim)
        self.rnn = nn.GRU(emb_dim + hid_dim * 2, hid_dim)

        self.fc_out = nn.Linear(hid_dim * 3 + emb_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input, hidden, encoder_outputs):
        input = input.unsqueeze(0)

        embedded = self.dropout(self.embedding(input))

        a = self.attention(hidden, encoder_outputs).unsqueeze(1)

        encoder_outputs = encoder_outputs.permute(1, 0, 2)
        weighted = torch.bmm(a, encoder_outputs).permute(1, 0, 2)

        rnn_input = torch.cat((embedded, weighted), dim=2)

        output, hidden = self.rnn(rnn_input, hidden.unsqueeze(0))

        output = output.squeeze(0)
        weighted = weighted.squeeze(0)
        embedded = embedded.squeeze(0)

        prediction = self.fc_out(
            torch.cat((output, weighted, embedded), dim=1)
        )

        return prediction, hidden.squeeze(0)


class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def forward(self, src, max_len, bos_idx, eos_idx):
        batch_size = src.shape[1]

        outputs = []
        encoder_outputs, hidden = self.encoder(src)

        input = torch.tensor([bos_idx] * batch_size).to(self.device)

        for _ in range(max_len):
            output, hidden = self.decoder(input, hidden, encoder_outputs)
            top1 = output.argmax(1)

            outputs.append(top1.unsqueeze(0))
            input = top1

        return torch.cat(outputs, dim=0)


# ===== SPELL CORRECTOR =====

class SpellCorrector:
    def __init__(self):
        self.device = torch.device("cpu")

        # Load tokenizer
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(SPM_PATH)

        self.vocab_size = self.sp.get_piece_size()

        self.bos_id = self.sp.bos_id()
        self.eos_id = self.sp.eos_id()
        self.pad_id = self.sp.pad_id()

        EMB_DIM = 300
        HID_DIM = 384
        DROPOUT = 0.5

        attn = Attention(HID_DIM)
        enc = Encoder(self.vocab_size, EMB_DIM, HID_DIM, DROPOUT)
        dec = Decoder(self.vocab_size, EMB_DIM, HID_DIM, DROPOUT, attn)

        self.model = Seq2Seq(enc, dec, self.device).to(self.device)

        # Load weight
        self.model.load_state_dict(
            torch.load(CKPT_PATH, map_location=self.device)
        )
        self.model.eval()

    def predict(self, text, max_len=150):
        tokens = self.sp.encode(text)
        tokens = [self.bos_id] + tokens + [self.eos_id]

        src_tensor = torch.LongTensor(tokens).unsqueeze(1).to(self.device)

        with torch.no_grad():
            outputs = self.model(src_tensor, max_len, self.bos_id, self.eos_id)

        pred_ids = outputs.squeeze(1).tolist()

        if self.eos_id in pred_ids:
            pred_ids = pred_ids[:pred_ids.index(self.eos_id)]

        return self.sp.decode(pred_ids)


# ===== TEST =====
if __name__ == "__main__":
    model = SpellCorrector()
    print(model.predict("toi dang hoc ai"))