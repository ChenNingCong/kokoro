import wrapt
import torch
import os
os.environ["USE_TORCH"] = "1"
os.environ["USE_FLAX"] = '0'
import kokoro
from kokoro import KPipeline
import soundfile as sf
import torch

pipeline = KPipeline(lang_code='a')

torch.set_float32_matmul_precision('high')
argss = []
testresult = []
ggresult = []
@wrapt.transient_function_wrapper(kokoro,"KModel.forward_with_tokens")
def apply_forward_wrapper(wrapped, instance, args, kwargs):
    torch.manual_seed(0) 
    argss.append((wrapped, instance, args, kwargs))
    result = wrapped(*args, **kwargs)
    ggresult.append(result)
    return result

from typing import List
@torch.no_grad()
def forward_with_tokens(
    self,
    input_ids,
    ref_s: torch.FloatTensor,
    speed: float = 1
) -> tuple[torch.FloatTensor, torch.LongTensor]:
    if not isinstance(input_ids, list):
        input_list = [input_ids]
    else:
        input_list = input_ids
    for i, input_tensor in enumerate(input_list):
        if input_tensor.ndim == 2:
            input_tensor = input_tensor.squeeze(0)
        assert input_tensor.ndim == 1
        input_list[i] = input_tensor
    assert len(input_list) > 0 
    assert len(input_list) == ref_s.shape[0]

    # 1. Pad the list of tensors to a uniform length
    input_lengths = torch.tensor([len(t) for t in input_list], device=input_list[0].device, dtype=torch.long)
    max_len = input_lengths.max().item()

    input_ids = torch.nn.utils.rnn.pad_sequence(
        input_list,
        batch_first=True,
        padding_value=0
    )

    # 2. Correctly create the padding mask
    text_mask = torch.arange(max_len).unsqueeze(0).to(self.device)
    text_mask = text_mask.expand(len(input_list), -1)
    text_mask = torch.gt(text_mask, input_lengths.unsqueeze(1) - 1)
    
    bert_dur = self.bert(input_ids, attention_mask=(~text_mask).int())
    d_en = self.bert_encoder(bert_dur).transpose(-1, -2)
    s = ref_s[:, 128:]
    d = self.predictor.text_encoder(d_en, s, input_lengths, text_mask)
    # d : [batch_size, max_seq_len, hidden_size]
    x, _ = self.predictor.lstm(d)
    duration = self.predictor.duration_proj(x)
    duration = torch.sigmoid(duration).sum(axis=-1) / speed
    pred_dur = torch.round(duration).clamp(min=1).long()
    # indices = torch.repeat_interleave(torch.arange(input_ids.shape[1], device=self.device), pred_dur)
    indices = [torch.repeat_interleave(torch.arange(input_lengths[i].item(), device=self.device), pred_dur[i][:input_lengths[i].item()]) for i in range(input_ids.shape[0])]
    max_indice_len = max([len(i) for i in indices])    
    pred_aln_trg = torch.zeros((*input_ids.shape, max_indice_len), device=self.device)
    for i in range(input_ids.shape[0]):
        pred_aln_trg[i, indices[i], torch.arange(len(indices[i]))] = 1
        # pred_aln_trg = pred_aln_trg.unsqueeze(0).to(self.device)
    # pred_aln_trg : [batch_size, max_seq_len, max_indice_len]
    en = torch.bmm(d.transpose(-1, -2), pred_aln_trg)
    F0_pred, N_pred = self.predictor.F0Ntrain(en, s)
    t_en = self.text_encoder(input_ids, input_lengths, text_mask)
    asr = t_en @ pred_aln_trg
    audio = self.decoder(asr, F0_pred, N_pred, ref_s[:, :128]).squeeze(1)
    return audio, pred_dur

@wrapt.transient_function_wrapper(kokoro,"KModel.forward_with_tokens")
@torch.no_grad()
@torch.autocast(device_type='cuda', dtype=torch.bfloat16)
def apply_modify_wrapper(wrapped, instance, args, kwargs):
    torch.manual_seed(0) 
    self = instance
    input_ids, ref_s, speed = args
    N = 5
    result = forward_with_tokens(self, [input_ids for i in range(N)], torch.cat([ref_s for _ in range(N)],0), speed)
    result = result[0][0], result[0][1]
    testresult.append(result)
    return result

def test(id):
    text = '''
    [Kokoro](/kˈOkəɹO/) is an open-weight TTS model with 82 million parameters. Despite its lightweight architecture, it delivers comparable quality to larger models while being significantly faster and more cost-efficient. With Apache-licensed weights, [Kokoro](/kˈOkəɹO/) can be deployed anywhere from production environments to personal projects.
    '''
    for i, t in enumerate(text.split(',')):
        try:
            generator = pipeline(text=t, voice='af_heart')
            for _, (gs, ps, audio) in enumerate(generator):
                sf.write(f'{id}-{i}.wav', audio, 24000)
        except Exception as e:
            raise e

@apply_forward_wrapper
def test1():
    return test("baseline")

@apply_modify_wrapper
def test2():
    return test("batched")

test1()
test2()