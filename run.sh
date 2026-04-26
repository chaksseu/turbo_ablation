export NCCL_P2P_DISABLE=1
# export WANDB_NAME="b8_kld_t0.1_lr1e-6_d10"
export WANDB_NAME="b8_second_l1_lr1e-6_d50"

# gram loss options: second_kld, first_kld, first_l1, second_l1
accelerate launch --main_process_port 29503 src/train_cyclegan_turbo.py \
    --pretrained_model_name_or_path="stabilityai/sd-turbo" \
    --output_dir="output/cyclegan_turbo/my_horse2zebra_gram_cycle" \
    --dataset_folder "/workspace/PixelGen/datasets" \
    --train_img_prep "resize_286_randomcrop_256x256_hflip" --val_img_prep "no_resize" \
    --learning_rate="1e-6" --max_train_steps=25000 \
    --train_batch_size=2 --gradient_accumulation_steps=1 \
    --report_to "wandb" --tracker_project_name "gparmar_unpaired_h2z_gram_cycle" \
    --validation_steps 250 \
    --lambda_gan 0.5 \
    --lambda_idt 1 \
    --lambda_cycle 10 \
    --cycle_gram_model_name "dinov2_vitb14" \
    --cycle_gram_resize 256 \
    --dino_rel_model_name "dinov2_vitb14" \
    --dino_rel_resolutions "256,128,64" \
    --dino_rel_loss_variant "second_l1" \
    --dino_rel_tau 0.1 \
    --dino_rel_tokens 0 \
    --cache_dir "./ckpts"
