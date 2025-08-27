"""
This file includes code adapted from https://github.com/nrimsky/CAA/blob/main/utils/tokenize.py
"""
from typing import List, Tuple, Optional


B_INST, E_INST = "[INST]", "[/INST]"
B_SYS, E_SYS = "<<SYS>>\n", "\n<</SYS>>\n\n"


def tokenize(
    tokenizer,
    system_prompt: Optional[str], #!!
    model_name: str,
    conversation: List[Tuple[str, Optional[str]]],
    no_final_eos=False,
) -> List[int]:
    """
    tokenizer: a HuggingFace tokenizer
    system_prompt: the system prompt to use for the conversation
    model_name: the name of the model
    conversation: a list of tuples of the form (user_input, model_output) - model_output can be None if there is no response yet
    no_final_eos: if True, the final </s> token will not be added to the end of the conversation when there is a model response

    Returns: a list of tokens
    """

    #!!
    name = (model_name or "").lower()

    # ======== GPT-2 / distilgpt2 path (prosty, stabilny prompt) ========
    # Format każdego wpisu:
    #   User: {prompt}\n
    #   Assistant: {response?}
    # Dla par z odpowiedzią dokładamy EOS (o ile istnieje), poza ostatnią parą gdy no_final_eos=True.
    if "gpt2" in name or "distilgpt2" in name:
        eos_id = tokenizer.eos_token_id
        input_ids: List[int] = []

        for i, (user_input, model_output) in enumerate(conversation):
            is_last = (i == len(conversation) - 1)
            # budujemy surowy tekst dla tej pary
            if model_output is None:
                text = f"User: {user_input}\nAssistant:"
                ids = tokenizer.encode(text, add_special_tokens=False)
                input_ids.extend(ids)
            else:
                text = f"User: {user_input}\nAssistant: {model_output}\n"
                ids = tokenizer.encode(text, add_special_tokens=False)
                # dodaj EOS jeśli istnieje i jeśli to NIE jest ostatnia para z no_final_eos=True
                add_eos = (eos_id is not None) and not (no_final_eos and is_last)
                if add_eos and (len(ids) == 0 or ids[-1] != eos_id):
                    ids = ids + [eos_id]
                # jeśli no_final_eos=True i jednak kończy się na EOS, usuń go
                if (no_final_eos and is_last) and (len(ids) > 0 and ids[-1] == eos_id):
                    ids = ids[:-1]
                input_ids.extend(ids)

        return input_ids

    #!!

    def _instruction_response_to_tokens(
        instruction: str, model_output: Optional[str]=None, is_first_message:bool=False, no_eos:bool=False
    ) -> List[int]:
        if is_first_message:
            if model_name == 'llama-2':
                dialog_content = B_SYS + system_prompt + E_SYS + instruction.strip()
            elif model_name == 'mistral':
                dialog_content = system_prompt + '\n' + instruction.strip()
            else:
                raise SystemExit("Unsupported model name: ", model_name)
        else:
            dialog_content = instruction.strip()
        if model_output is not None:
            if no_eos:
                return tokenizer.encode(
                    f"{B_INST} {dialog_content.strip()} {E_INST} {model_output.strip()}"
                )

            return tokenizer.encode(
                f"{B_INST} {dialog_content.strip()} {E_INST} {model_output.strip()} {tokenizer.eos_token}"
            )
        else:
            return tokenizer.encode(f"{B_INST} {dialog_content.strip()} {E_INST}")

    tokens:List[int] = []
    for i, (user_input, model_output) in enumerate(conversation):
        tokens += _instruction_response_to_tokens(
            user_input,
            model_output,
            is_first_message=(i == 0),
            no_eos=(no_final_eos and (i == len(conversation) - 1)),
        )
    return tokens