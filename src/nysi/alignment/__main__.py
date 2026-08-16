"""
NYSI Alignment & Instruction Tuning CLI Executable
Run via: `python -m nysi.alignment [command] [args]`
"""

import json
import os
import shutil
import sys
import tempfile
import numpy as np
from nysi.alignment.data import Conversation, InstructionCorpus, InstructionExample
from nysi.alignment.dpo import DPOConfig, DPOExample, DPOTrainingEngine
from nysi.alignment.evaluation import AlignmentEvaluator
from nysi.alignment.formatting import ConversationFormatter, ConversationTemplate
from nysi.alignment.preference import PreferenceCorpus, PreferenceExample
from nysi.alignment.quality import InstructionQualityFilter
from nysi.alignment.sft import SFTConfig, SFTTrainingEngine
from nysi.alignment.sft_dataset import SFTDataset
from nysi.alignment.splits import split_instruction_dataset
from nysi.tokenizer.bpe import BPETokenizer


def main() -> None:
    """CLI Entry Point for NYSI Alignment Subsystem."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help", "demo"):
        run_alignment_demo()
        return

    command = args[0].lower()

    if command == "inspect-sft":
        filepath = args[1] if len(args) > 1 else "dataset.jsonl"
        convs = InstructionCorpus.load_file(filepath)
        flt = InstructionQualityFilter()
        clean_convs, report = flt.filter_conversations(convs)

        print("=" * 60)
        print(" NYSI SFT Dataset Inspector")
        print("=" * 60)
        print(f"File Path         : {filepath}")
        print(f"Total Examples    : {report.total_examples}")
        print(f"Accepted Examples : {report.accepted}")
        print(f"Rejected Examples : {report.rejected}")
        print(f"Duplicates        : {report.duplicate}")
        print("=" * 60)

    elif command == "inspect-dpo":
        filepath = args[1] if len(args) > 1 else "preferences.jsonl"
        prefs = PreferenceCorpus.load_file(filepath)

        print("=" * 60)
        print(" NYSI DPO Preference Inspector")
        print("=" * 60)
        print(f"File Path         : {filepath}")
        print(f"Total Preferences : {len(prefs)}")
        if prefs:
            print(f"Sample Prompt     : {prefs[0].prompt[:50]}...")
            print(f"Sample Chosen     : {prefs[0].chosen[:50]}...")
            print(f"Sample Rejected   : {prefs[0].rejected[:50]}...")
        print("=" * 60)


def run_alignment_demo() -> None:
    """Runs a complete synthetic SFT & DPO alignment demonstration."""
    print("=" * 65)
    print(" NYSI Phase 10: Instruction Tuning & Alignment Demonstration")
    print("=" * 65)

    temp_dir = tempfile.mkdtemp()
    try:
        # 1. Synthetic Instruction Dataset
        sft_data = [
            InstructionExample(
                instruction="What is 2 + 2?",
                output="2 + 2 equals 4.",
                system="You are NYSI, an AI assistant.",
            ),
            InstructionExample(
                instruction="What is Python?",
                output="Python is a high-level programming language.",
                system="You are NYSI, an AI assistant.",
            ),
            InstructionExample(
                instruction="What is artificial intelligence?",
                output="AI is the computer science field building intelligent software.",
                system="You are NYSI, an AI assistant.",
            ),
        ]
        convs = [ex.to_conversation() for ex in sft_data]

        print("1. Instruction Dataset & Quality Filtering:")
        cleaner = InstructionQualityFilter()
        clean_convs, report = cleaner.filter_conversations(convs)
        print(f"   Total Examples : {report.total_examples}")
        print(f"   Accepted       : {report.accepted}")

        # Tokenizer setup
        tokenizer = BPETokenizer()
        sample_corpus = [
            "What is 2 + 2?",
            "2 + 2 equals 4.",
            "Python is a high-level programming language.",
            "AI is the computer science field building intelligent software.",
            "You are NYSI, an AI assistant.",
        ]
        tokenizer.train(sample_corpus, vocab_size=300)
        vocab_size = len(tokenizer.vocab)

        # Build SFT Dataset with Response-Only Loss Masking
        sft_ds = SFTDataset(clean_convs, tokenizer, max_seq_len=128, pad_token_id=0)
        ex0 = sft_ds[0]

        print("\n2. SFT Response-Only Loss Masking:")
        print(f"   Total Sequence Tokens : {ex0.total_tokens}")
        print(f"   Supervised Tokens     : {ex0.supervised_tokens}")
        print(f"   Masked Tokens         : {ex0.masked_tokens}")
        print(f"   Utilization Ratio     : {ex0.utilization_ratio:.2%}")

        # Execute SFT Training
        sft_config = SFTConfig(
            vocab_size=vocab_size,
            d_model=16,
            num_heads=2,
            num_layers=1,
            d_ff=32,
            max_seq_len=128,
            batch_size=2,
            micro_batch_size=1,
            gradient_accumulation_steps=2,
            learning_rate=2e-3,
            warmup_steps=2,
            total_steps=10,
            seed=42,
            checkpoint_dir=os.path.join(temp_dir, "sft_ckpt"),
            experiments_dir=os.path.join(temp_dir, "exp"),
        )

        sft_engine = SFTTrainingEngine(sft_config)
        print("\n3. SFT Training Execution:")
        sft_history = sft_engine.train(sft_ds)
        init_sft_loss = sft_history.metrics_list[0].training_loss
        final_sft_loss = sft_history.metrics_list[-1].training_loss
        loss_reduction = (((init_sft_loss - final_sft_loss) / max(init_sft_loss, 1e-6)) * 100.0) if init_sft_loss > 0 else 0.0
        print(f"   Initial SFT Loss      : {init_sft_loss:.4f}")
        print(f"   Final SFT Loss        : {final_sft_loss:.4f}")
        print(f"   SFT Loss Reduction    : {loss_reduction:.1f}%")

        # 4. Preference Dataset & DPO Training
        pref_data = [
            PreferenceExample(
                prompt="What is 2 + 2?",
                chosen="2 + 2 equals 4.",
                rejected="2 + 2 equals 5.",
            )
        ]
        pref_conv_chosen = [InstructionExample(instruction=p.prompt, output=p.chosen).to_conversation() for p in pref_data]
        pref_conv_rejected = [InstructionExample(instruction=p.prompt, output=p.rejected).to_conversation() for p in pref_data]

        ds_chosen = SFTDataset(pref_conv_chosen, tokenizer, max_seq_len=128)
        ds_rejected = SFTDataset(pref_conv_rejected, tokenizer, max_seq_len=128)
        dpo_examples = [DPOExample(chosen=ds_chosen[0], rejected=ds_rejected[0])]

        dpo_config = DPOConfig(
            vocab_size=vocab_size,
            d_model=16,
            num_heads=2,
            num_layers=1,
            d_ff=32,
            max_seq_len=128,
            beta=0.1,
            learning_rate=1e-4,
            warmup_steps=2,
            total_steps=5,
            seed=42,
            checkpoint_dir=os.path.join(temp_dir, "dpo_ckpt"),
            experiments_dir=os.path.join(temp_dir, "exp"),
        )

        dpo_engine = DPOTrainingEngine(dpo_config, policy_model=sft_engine.model)
        print("\n4. Direct Preference Optimization (DPO):")
        dpo_history = dpo_engine.train(dpo_examples)
        init_dpo_loss = dpo_history.metrics_list[0].training_loss
        final_dpo_loss = dpo_history.metrics_list[-1].training_loss
        print(f"   Initial DPO Loss      : {init_dpo_loss:.4f}")
        print(f"   Final DPO Loss        : {final_dpo_loss:.4f}")

        # 5. Alignment & Generation Evaluation
        evaluator = AlignmentEvaluator(tokenizer=tokenizer)
        acc, margin = evaluator.evaluate_preference(
            policy_model=dpo_engine.policy_model,
            reference_model=dpo_engine.reference_model,
            examples=dpo_examples,
            beta=0.1,
        )
        print("\n5. Alignment Evaluation Results:")
        print(f"   Preference Accuracy   : {acc * 100:.1f}%")
        print(f"   Preference Margin     : {margin:+.4f}")

        gen_stats = evaluator.evaluate_generation(dpo_engine.policy_model, ["What is 2 + 2?"], max_new_tokens=10)
        print(f"   Generation Speed      : {gen_stats['tokens_per_second']:.1f} tok/s")
        print("=" * 65)

    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
