from transformers import Qwen3_5ForConditionalGeneration

class StudentQwen3_5ForConditionalGeneration(Qwen3_5ForConditionalGeneration):
    def forward(self, *args, **kwargs):
        outputs = super().forward(*args, **kwargs)

        # TODO：在这里替换/改写 student 的计算方式
        # 1) 如果你不使用 use_liger_kernel：GKD 默认分支会用 outputs.logits
        # 2) 如果你使用 use_liger_kernel：GKD 会用 outputs.last_hidden_state + lm_head.weight
        return outputs