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
    
    # vit_tinyモデルを構築
    model = vits.vit_tiny(patch_size=16)
    
    # モデルの重みをロード
    logger.info(f"モデルをロード中: {model_path}")
    state_dict = torch.load(model_path, map_location='cpu')
    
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
    img = Image.fromarray(center_slice_normalized, mode='L')  # グレースケール
    
    # RGBに変換（3チャネルに複製）
    img = img.convert('RGB')
    
    return img, center_slice


def extract_feature_map(model, npy_path, device):
    """npyファイルから特徴マップを抽出（パッチトークンのみ）"""
    # 画像前処理
    transform = transforms.Compose([
        transforms.Resize(1024),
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
        patch_tokens = x[:, 1:, :]  # shape: (1, 196, 192)
    
    return patch_tokens.cpu().numpy()[0]  # shape: (196, 192)


def apply_pca_to_feature_map(feature_map, target_size=96):
    """特徴マップにPCAを適用して3チャネルに削減し、元画像サイズにinterpolate"""
    # feature_map shape: (196, 192) -> PCAで (196, 3) に削減
    print(f"特徴マップの形状: {feature_map.shape}")
    
    pca = PCA(n_components=3)
    feature_map_pca = pca.fit_transform(feature_map)  # shape: (196, 3)
    
    # 14x14の画像に再構成（196 = 14*14）
    h = w = int(np.sqrt(feature_map.shape[0]))
    feature_map_pca = feature_map_pca.reshape(h, w, 3)
    logger.info(f"PCA後の形状: {feature_map_pca.shape}")
    
    # 元画像サイズ（96x96）にinterpolate
    feature_map_pca_resized = np.zeros((target_size, target_size, 3))
    for i in range(3):
        # PILを使って各チャネルをリサイズ
        channel = feature_map_pca[:, :, i]
        # 0-255に正規化
        channel_normalized = ((channel - channel.min()) / (channel.max() - channel.min()) * 255).astype(np.uint8)
        channel_img = Image.fromarray(channel_normalized, mode='L')
        #channel_resized = channel_img
        channel_resized = channel_img.resize((target_size, target_size), Image.BILINEAR)
        feature_map_pca_resized[:, :, i] = np.array(channel_resized) / 255.0
    
    logger.info(f"Interpolate後の形状: {feature_map_pca_resized.shape}")
    
    return feature_map_pca_resized


def visualize_feature_map(npy_path, feature_map_pca, save_path='feature_map_pca.png'):
    """元画像と特徴マップを並べて可視化"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # 元画像（中央スライス）
    img, center_slice = load_npy_image(npy_path)
    axes[0].imshow(center_slice, cmap='gray')
    axes[0].set_title('Original Image (Center Slice)')
    axes[0].axis('off')
    
    # PCAで3チャネルに削減した特徴マップ
    axes[1].imshow(feature_map_pca)
    axes[1].set_title('Feature Map (PCA 3 channels)')
    axes[1].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    logger.info(f"可視化を保存しました: {save_path}")
    plt.close()


def main():
    """メイン処理"""
    # 設定
    model_path = 'checkpoint0300_mri.pth'
    npy_path = 'images/cent001_data.npy'  # 処理するnpyファイル
    
    # モデルをロード
    model, device = load_model(model_path)
    
    # 特徴マップを抽出
    logger.info(f"\n画像を処理中: {npy_path}")
    feature_map = extract_feature_map(model, npy_path, device)
    
    # PCAで3チャネルに削減
    feature_map_pca = apply_pca_to_feature_map(feature_map)
    
    # 可視化
    visualize_feature_map(npy_path, feature_map_pca)
    
    # 結果を保存
    np.save('feature_map_pca.npy', feature_map_pca)
    logger.info("\n特徴マップを保存しました: feature_map_pca.npy")


if __name__ == '__main__':
    main()

