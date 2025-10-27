"""
保存したモデルから特徴マップを抽出し、PCAで3チャネルに削減して可視化するスクリプト
"""
import torch
import numpy as np
from pathlib import Path
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from torchvision import transforms
from PIL import Image
from loguru import logger
import vision_transformer as vits


def load_model(model_path='checkpoint.pth', device='cuda'):
    """モデルをロード"""
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    
    # vit_baseモデルを構築（embed_dim=768）
    model = vits.vit_base(patch_size=16)
    
    # モデルの重みをロード
    logger.info(f"モデルをロード中: {model_path}")
    state_dict = torch.load(model_path, map_location='cpu', weights_only=False)
    
    # チェックポイント形式かモデル形式かを判定
    if isinstance(state_dict, dict) and ('teacher' in state_dict or 'student' in state_dict):
        state_dict = state_dict.get('teacher', state_dict.get('student', state_dict))
    
    # プレフィックスを除去
    model_state_dict = {}
    for k, v in state_dict.items():
        k = k.replace("module.", "").replace("backbone.", "")
        if not k.startswith('head.'):
            model_state_dict[k] = v
    
    model.load_state_dict(model_state_dict, strict=False)
    model.to(device)
    model.eval()
    logger.info(f"モデルをロードしました")
    
    return model, device


def load_npy_image(npy_path):
    """npyファイルから中央のスライスを取得"""
    # 3D MRI画像をロード (96, 96, 96)
    volume = np.load(npy_path)
    logger.info(f"ボリュームの形状: {volume.shape}")
    
    # 中央のスライスを取得
    center_slice_idx = volume.shape[2] // 2
    center_slice = volume[:, :, center_slice_idx]  # shape: (96, 96)
    logger.info(f"中央スライス (インデックス {center_slice_idx}): {center_slice.shape}")
    
    # 0-255の範囲に変換してPIL Imageに変換
    center_slice_normalized = (center_slice * 255).astype(np.uint8)
    img = Image.fromarray(center_slice_normalized)  # グレースケール
    
    # RGBに変換（3チャネルに複製）
    img = img.convert('RGB')
    
    return img, center_slice


def extract_feature_map(model, npy_path, device, input_size=224):
    """npyファイルから特徴マップを抽出（パッチトークンのみ）"""
    # 画像前処理
    transform = transforms.Compose([
        transforms.Resize(input_size),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    
    # npyファイルから中央スライスを取得
    img, _ = load_npy_image(npy_path)
    img_tensor = transform(img).unsqueeze(0).to(device)
    
    # 特徴マップを抽出（パッチトークンのみ、CLSトークンを除く）
    with torch.no_grad():
        x = model.prepare_tokens(img_tensor)
        for blk in model.blocks:
            x = blk(x)
        x = model.norm(x)
        
        # CLSトークンを除いたパッチトークンのみ取得
        patch_tokens = x[:, 1:, :]
    
    return patch_tokens.cpu().numpy()[0]


def apply_pca_to_feature_map(feature_map, target_size=96, interpolate=True):
    """特徴マップにPCAを適用して3チャネルに削減"""
    # feature_map shape: (num_patches, embed_dim)
    # vit_tiny: (196, 192), vit_base: (196, 768), etc.
    logger.info(f"特徴マップの形状: {feature_map.shape}")
    
    pca = PCA(n_components=3)
    feature_map_pca = pca.fit_transform(feature_map)  # shape: (196, 3)
    
    # 14x14の画像に再構成（196 = 14*14）
    h = w = int(np.sqrt(feature_map.shape[0]))
    feature_map_pca = feature_map_pca.reshape(h, w, 3)
    logger.info(f"PCA後の形状: {feature_map_pca.shape}")
    
    if not interpolate:
        # interpolateなし：そのままのサイズを返す
        # 0-1の範囲に正規化
        for i in range(3):
            channel = feature_map_pca[:, :, i]
            feature_map_pca[:, :, i] = (channel - channel.min()) / (channel.max() - channel.min())
        logger.info(f"Interpolateなし、元のサイズ: {feature_map_pca.shape}")
        return feature_map_pca
    
    # 元のコード：元画像サイズ（96x96）にinterpolate
    # 元画像サイズ（96x96）にinterpolate
    feature_map_pca_resized = np.zeros((target_size, target_size, 3))
    for i in range(3):
        # PILを使って各チャネルをリサイズ
        channel = feature_map_pca[:, :, i]
        # 0-255に正規化
        channel_normalized = ((channel - channel.min()) / (channel.max() - channel.min()) * 255).astype(np.uint8)
        channel_img = Image.fromarray(channel_normalized)
        #channel_resized = channel_img
        channel_resized = channel_img.resize((target_size, target_size), Image.BILINEAR)
        feature_map_pca_resized[:, :, i] = np.array(channel_resized) / 255.0
    
    logger.info(f"Interpolate後の形状: {feature_map_pca_resized.shape}")
    
    return feature_map_pca_resized


def visualize_feature_map_multi_size(npy_path, results_dict, save_path='feature_map_comparison.png'):
    """複数の入力サイズの特徴マップを1枚の画像に可視化"""
    # 2x3のグリッド（元画像 + 5つの入力サイズ）
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 元画像（中央スライス）
    img, center_slice = load_npy_image(npy_path)
    
    # 左上に元画像
    axes[0, 0].imshow(center_slice, cmap='gray')
    axes[0, 0].set_title('Original Image', fontsize=24)
    axes[0, 0].axis('off')
    
    # 各入力サイズの結果を表示
    sizes = [224, 256, 512, 1024, 2048]
    positions = [
        (0, 1), (0, 2),  # 1行目: 224, 256
        (1, 0), (1, 1), (1, 2)  # 2行目: 512, 1024, 2048
    ]
    
    for i, size in enumerate(sizes):
        feature_map_pca = results_dict[size]
        row, col = positions[i]
        axes[row, col].imshow(feature_map_pca)
        axes[row, col].set_title(f'Input Size: {size}x{size}', fontsize=24)
        axes[row, col].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    logger.info(f"可視化を保存しました: {save_path}")
    plt.close()


def main():
    """メイン処理"""
    # 設定
    model_path = 'checkpoint0500.pth'
    npy_path = './test_npy/numpy_images/ych_lung_srt2_0_data.npy'  # 処理するnpyファイル
    
    # 入力サイズのリスト
    input_sizes = [224, 256, 512, 1024, 2048]
    
    # モデルをロード
    model, device = load_model(model_path)
    
    # 各入力サイズで特徴マップを抽出して比較
    logger.info(f"\n画像を処理中: {npy_path}")
    results_dict = {}
    
    for input_size in input_sizes:
        logger.info(f"\n入力サイズ {input_size}x{input_size} で処理中...")
        
        # 特徴マップを抽出
        feature_map = extract_feature_map(model, npy_path, device, input_size=input_size)
        
        # PCAを適用して可視化用に変換
        feature_map_pca = apply_pca_to_feature_map(feature_map, target_size=96, interpolate=False)
        
        results_dict[input_size] = feature_map_pca
        logger.info(f"完了: 入力サイズ {input_size}x{input_size}")
    
    # 全ての結果を1枚の画像に可視化
    visualize_feature_map_multi_size(npy_path, results_dict)
    logger.info("\n全サイズの比較結果を保存しました: feature_map_comparison.png")


if __name__ == '__main__':
    main()

