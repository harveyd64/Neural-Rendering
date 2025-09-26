import os
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

# Set global variables and source/destination locations
imageFolder = "flower/images_downscaled"
poseFile = "flower/poses_bounds.npy"
renderFolder = "flower/images_rendered"

image_width = 32
image_height = 24
num_epochs = 10
rays_per_batch = 256
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Positional encoding to higher dimensions
def positional_encoding(coords, num_frequencies):
    """
    coords: (..., 3) tensor of xyz coords or directions
    num_frequencies: number of frequency bands
    returns: (..., 3 * (2 * num_frequencies + 1)) encoded vector
    """
    coords = coords.to(torch.float32)
    # freq_bands: [1, 2, 4, ... , 2^(num_frequencies-1)]
    freq_bands = 2.0 ** torch.arange(0, num_frequencies, dtype=torch.float32, device=coords.device)

    # Start with the original coordinates
    encodings = [coords]

    # For each frequency band, append sin(coords * f * pi) and cos(...)
    for f in freq_bands:
        encodings.append(torch.sin(coords * f * np.pi))
        encodings.append(torch.cos(coords * f * np.pi))

    encoded = torch.cat(encodings, dim=-1)
    return encoded


# Neural Radiance Field
class NeuralRadianceField(nn.Module):
    def __init__(self, pos_freqs=4, dir_freqs=2, hidden_dim=128):
        super().__init__()
        self.pos_freqs = pos_freqs
        self.dir_freqs = dir_freqs

        # input dims after positional encoding
        self.pos_input_dim = 3 * (2 * pos_freqs + 1)
        self.dir_input_dim = 3 * (2 * dir_freqs + 1)

        # main MLP for position
        self.layers = nn.Sequential(
            nn.Linear(self.pos_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        # skip connection that takes pos encoding + hidden and projects back to hidden
        self.skip = nn.Linear(self.pos_input_dim + hidden_dim, hidden_dim)

        # outputs
        self.output_sigma = nn.Linear(hidden_dim, 1)
        self.output_feat = nn.Linear(hidden_dim, hidden_dim)

        # view-dependent network to predict RGB from features and direction encoding
        self.view_layers = nn.Sequential(
            nn.Linear(hidden_dim + self.dir_input_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 3),
            nn.Sigmoid()
        )

    def forward(self, x, d):
        """
        x: (..., 3) sample positions
        d: (..., 3) ray directions
        returns: sigma (...,1), rgb (...,3), feat (..., hidden_dim)
        """
        x_enc = positional_encoding(x, self.pos_freqs)
        d_enc = positional_encoding(d, self.dir_freqs)

        h = self.layers(x_enc)
        h = torch.cat([h, x_enc], dim=-1)
        h = F.relu(self.skip(h))

        sigma = F.relu(self.output_sigma(h))
        feat = F.relu(self.output_feat(h))
        rgb = self.view_layers(torch.cat([feat, d_enc], dim=-1))
        return sigma, rgb, feat


# Ray generation
def generate_rays(c2w, H, W, focal):
    """
    c2w: (3,4) or (4,4) camera-to-world matrix as numpy array
    H, W: image height and width (pixels)
    focal: focal length (pixels)
    returns: rays_o (R,3), rays_d (R,3) on the configured device
    """
    i, j = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing='ij')
    dirs = torch.stack([(j - W / 2) / focal, -(i - H / 2) / focal, torch.ones_like(i)], -1).to(torch.float32)
    dirs = dirs / torch.norm(dirs, dim=-1, keepdim=True)  # normalise

    rot = torch.from_numpy(np.asarray(c2w[:3, :3])).to(torch.float32).to(device)
    trans = torch.from_numpy(np.asarray(c2w[:3, 3])).to(torch.float32).to(device)

    dirs_world = dirs.reshape(-1, 3) @ rot.T
    rays_o = trans.expand(dirs_world.shape[0], 3)
    return rays_o.to(device), dirs_world.to(device)


# Volume rendering
def render_rays(model, rays_o, rays_d, near, far, N_samples=32):
    """
    Renders colours for a batch of rays using stratified sampling (uniform here).
    rays_o: (R,3)
    rays_d: (R,3)
    near, far: scalar bounds
    returns: pixel_colours (R,3), sigma (R, N_samples), feats (R, N_samples, feat_dim)
    """
    R = rays_o.shape[0]
    t_vals = torch.linspace(0.0, 1.0, N_samples, device=device)
    z_vals = near * (1.0 - t_vals) + far * t_vals  # linear sampling between near and far
    z_vals = z_vals.expand(R, N_samples)  # (R, N_samples)

    pts = rays_o.unsqueeze(1) + rays_d.unsqueeze(1) * z_vals.unsqueeze(2)  # (R, N_samples, 3)
    pts_flat = pts.reshape(-1, 3)
    dirs_flat = rays_d.unsqueeze(1).expand_as(pts).reshape(-1, 3)

    sigma, rgb, feats = model(pts_flat, dirs_flat)
    sigma = sigma.reshape(R, N_samples)
    rgb = rgb.reshape(R, N_samples, 3)
    feats = feats.reshape(R, N_samples, -1)

    delta = (far - near) / N_samples
    alpha = 1 - torch.exp(-sigma * delta)  # (R, N_samples)
    # compute transmittance T: cumulative product of (1 - alpha)
    T = torch.cumprod(torch.cat([torch.ones((R, 1), device=device), 1 - alpha + 1e-10], dim=1), dim=1)[:, :-1]
    weights = T * alpha  # (R, N_samples)

    pixel_colours = torch.sum(weights.unsqueeze(-1) * rgb, dim=1)  # (R, 3)
    return pixel_colours, sigma, feats



# Training function
def train_model(name, loss_type="default", lambda_reg=1e-3):
    poses_bounds = np.load(poseFile)
    N = poses_bounds.shape[0]

    poses = poses_bounds[:, :-2].reshape(N, 3, 5)
    bounds = poses_bounds[:, -2:]

    H = int(poses[0, 0, 4])
    W = int(poses[0, 1, 4])
    focal = poses[0, 2, 4]
    c2w = poses[:, :, :4]  # (N, 3, 4) camera-to-world matrices

    # load images matching poses
    imgs = sorted([f for f in os.listdir(imageFolder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    images = [
        Image.open(os.path.join(imageFolder, f)).convert("RGB").resize((W, H))
        for f in imgs
    ]
    images = torch.stack([torch.from_numpy(np.array(img)).float() / 255.0 for img in images])

    val_split = max(1, int(0.1 * N))
    train_idx = list(range(N - val_split))
    train_images = images[train_idx].to(device)
    train_c2w = c2w[train_idx]
    train_bounds = bounds[train_idx]

    rays = [generate_rays(train_c2w[i], H, W, focal) for i in range(len(train_idx))]

    model = NeuralRadianceField().to(device)
    optim = torch.optim.Adam(model.parameters(), lr=5e-4)
    mse = nn.MSELoss()

    for epoch in range(1, num_epochs + 1):
        model.train()
        for i, (rays_o, rays_d) in enumerate(rays):
            gt = train_images[i].reshape(-1, 3)  # ground truth pixels for this view
            perm = torch.randperm(gt.shape[0])
            rays_o_shuff, rays_d_shuff, gt_shuff = rays_o[perm], rays_d[perm], gt[perm]

            for start in range(0, gt_shuff.shape[0], rays_per_batch):
                end = min(start + rays_per_batch, gt_shuff.shape[0])
                ro = rays_o_shuff[start:end]
                rd = rays_d_shuff[start:end]
                tgt = gt_shuff[start:end]

                pred, sigma, feats = render_rays(model, ro, rd, train_bounds[i][0], train_bounds[i][1])
                loss = mse(pred, tgt)

                if loss_type == "weight":
                    reg = lambda_reg * sum(p.norm() for p in model.parameters()) ** 2
                    loss = loss + reg
                elif loss_type == "smoothness":
                    # smoothness on consecutive feature samples along each ray
                    if feats.shape[1] > 1:
                        grad = feats[:, 1:, :] - feats[:, :-1, :]
                        reg = lambda_reg * grad.norm(dim=-1).mean() ** 2
                        loss = loss + reg
                elif loss_type == "sparsity":
                    reg = lambda_reg * (sigma.mean() ** 2)
                    loss = loss + reg

                optim.zero_grad()
                loss.backward()
                optim.step()

            # free GPU cache occasionally
            torch.cuda.empty_cache()

        # After each epoch, print/record training status
        print(f"Epoch {epoch}/{num_epochs} finished for model '{name}'.")

    # Render first view and save
    model.eval()
    os.makedirs(renderFolder, exist_ok=True)
    rays_o, rays_d = generate_rays(c2w[0], H, W, focal)
    with torch.no_grad():
        rgb, _, _ = render_rays(model, rays_o, rays_d, bounds[0][0], bounds[0][1])
        img = (rgb.reshape(H, W, 3).cpu().numpy() * 255).astype(np.uint8)
        save_path = os.path.join(renderFolder, f"{name}.png")
        Image.fromarray(img).save(save_path)
        print(f"Saved render to: {save_path}")


# Train with all loss function variants
if __name__ == "__main__":
    train_model("default", "default")
    train_model("weight", "weight")
    train_model("smoothness", "smoothness")
    train_model("sparsity", "sparsity")
