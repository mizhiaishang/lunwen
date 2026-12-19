import numpy as np


def verifier(model_dir):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
    processor.image_processor.size = {'longest_edge': 1024}
    model = AutoModelForImageTextToText.from_pretrained(
        model_dir, dtype=torch.float32, local_files_only=True).eval()
    tokens = []
    for letter in ('A', 'B', 'C'):
        encoded = [processor.tokenizer.encode(value, add_special_tokens=False) for value in (letter, ' ' + letter)]
        if any(len(value) != 1 for value in encoded):
            raise ValueError('Answer token mismatch')
        tokens.append(sorted({value[0] for value in encoded}))
    return processor, model, tokens


def verify(photos, first, second, processor, model, token_ids):
    import torch

    evidence = []
    for flipped in (False, True):
        candidates = [second, first] if flipped else [first, second]
        question = ('These views belong to one mapped indoor region. Which room type is supported by the visible '
                    f'objects and arrangement? A: {candidates[0]}. B: {candidates[1]}. '
                    'C: neither option has enough visible evidence. Answer with one letter: A, B, or C.')
        content = [{'type': 'image'} for photo in photos] + [{'type': 'text', 'text': question}]
        prompt = processor.apply_chat_template([{'role': 'user', 'content': content}], add_generation_prompt=True)
        prompt += 'Answer:'
        inputs = processor(text=prompt, images=photos, return_tensors='pt')
        with torch.inference_mode():
            logits = model(**inputs, use_cache=False).logits[0, -1]
            alternatives = torch.stack([torch.logsumexp(logits[identities], dim=0) for identities in token_ids])
            log_probability = alternatives.log_softmax(dim=0).numpy()
        if flipped:
            log_probability = log_probability[[1, 0, 2]]
        evidence.append({'flipped': flipped, 'log_probabilities_original_order': log_probability.tolist(),
                         'prompt_token_count': int(inputs.input_ids.shape[1])})
    joint = np.mean([row['log_probabilities_original_order'] for row in evidence], axis=0)
    selected = int(joint.argmax())
    return {'type': first if selected in (0, 2) else second, 'abstained': selected == 2,
            'first': first, 'second': second, 'mean_log_probabilities': joint.tolist(), 'order_checks': evidence}
