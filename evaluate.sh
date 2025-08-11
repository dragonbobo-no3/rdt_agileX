python -m scripts.agilex_evaluate \
    --use_actions_interpolation \
    --pretrained_model_name_or_path="checkpoints/rdt-1b-agilex/checkpoint-11000" \
    --lang_embeddings_path="outs/pick_and_place.pt"
