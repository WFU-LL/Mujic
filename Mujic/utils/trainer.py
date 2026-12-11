import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from typing import Dict, Any, Optional
import logging
from pathlib import Path
import time
import os
from torch.cuda.amp import GradScaler, autocast
from transformers import get_linear_schedule_with_warmup

class ModelTrainer:
    def __init__(self, config: Dict[str, Any]):
        """Initialize the ModelTrainer with configuration."""
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.scaler = GradScaler()
        
    def setup_model(self, model: nn.Module):
        """Setup model with optimizer and scheduler."""
        self.model = model.to(self.device)
        
        # Initialize optimizer with gradient clipping
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.config.get('learning_rate', 1e-4),
            weight_decay=self.config.get('weight_decay', 0.01)
        )
        
        # Initialize scheduler with warmup
        num_training_steps = self.config.get('num_training_steps', 1000)
        num_warmup_steps = self.config.get('num_warmup_steps', 100)
        
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps
        )
        
    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Perform a single training step with mixed precision."""
        self.model.train()
        self.optimizer.zero_grad()
        
        with autocast():
            outputs = self.model(**batch)
            loss = outputs.loss
            
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.get('max_grad_norm', 1.0))
        
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.scheduler.step()
        
        return {'loss': loss.item()}
        
    def evaluate(self, eval_dataloader: DataLoader) -> Dict[str, float]:
        """Evaluate the model on the evaluation dataset."""
        self.model.eval()
        total_loss = 0
        num_batches = 0
        
        with torch.no_grad():
            for batch in eval_dataloader:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                outputs = self.model(**batch)
                total_loss += outputs.loss.item()
                num_batches += 1
                
        return {'eval_loss': total_loss / num_batches}
        
    def save_model(self, path: str):
        """Save model and optimizer state."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'scaler_state_dict': self.scaler.state_dict(),
            'config': self.config
        }, path)
        
    def load_model(self, path: str):
        """Load model and optimizer state."""
        checkpoint = torch.load(path)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
        self.config = checkpoint['config']
        
    def setup_logging(self):
        """设置日志"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(self.config.LOG_DIR / "training.log"),
                logging.StreamHandler()
            ]
        )
    
    def train(self, train_loader: DataLoader, val_loader: DataLoader):
        """完整的训练流程"""
        if self.config.MODEL_CONFIG['qwen']['trainable']:
            if self.config.MODEL_CONFIG['qwen']['train_mode'] == 'sft':
                # 模式一：SFT + 图像训练 + 分类训练
                self.train_sft(train_loader, val_loader)
                self.train_image_and_classifier(train_loader, val_loader)
            elif self.config.MODEL_CONFIG['qwen']['train_mode'] == 'grpo':
                # 模式二：SFT + GRPO + 图像训练 + 分类训练
                self.train_sft(train_loader, val_loader)
                self.train_grpo(train_loader, val_loader)
                self.train_image_and_classifier(train_loader, val_loader)
            else:
                # 模式三：SFT + GPO + 图像训练 + 分类训练
                self.train_sft(train_loader, val_loader)
                self.train_gpo(train_loader, val_loader)
                self.train_image_and_classifier(train_loader, val_loader)
        else:
            # 模式四：图像训练 + 分类训练
            self.train_image_and_classifier(train_loader, val_loader)
    
    def train_sft(self, train_loader: DataLoader, val_loader: DataLoader):
        """SFT训练阶段"""
        logging.info("Starting SFT training phase...")
        self.model.train_mode = 'sft'
        
        # 只训练LoRA参数
        for name, param in self.model.named_parameters():
            if 'lora' not in name:
                param.requires_grad = False
        
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(self.config.NUM_EPOCHS):
            train_loss = self._train_epoch(train_loader, epoch)
            val_loss = self._validate(val_loader, epoch)
            
            self.scheduler.step(val_loss)
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self._save_model('sft/best_model.pth')
                patience_counter = 0
            else:
                patience_counter += 1
            
            if patience_counter >= self.config.PATIENCE:
                logging.info("Early stopping triggered in SFT phase")
                break
    
    def train_gpo(self, train_loader: DataLoader, val_loader: DataLoader):
        """GPO训练阶段"""
        logging.info("Starting GPO training phase...")
        self.model.train_mode = 'gpo'
        
        # 加载SFT阶段的最佳模型
        self._load_model('sft/best_model.pth')
        
        # 继续训练LoRA参数
        for name, param in self.model.named_parameters():
            if 'lora' not in name:
                param.requires_grad = False
        
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(self.config.NUM_EPOCHS):
            train_loss = self._train_epoch(train_loader, epoch)
            val_loss = self._validate(val_loader, epoch)
            
            self.scheduler.step(val_loss)
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self._save_model('gpo/best_model.pth')
                patience_counter = 0
            else:
                patience_counter += 1
            
            if patience_counter >= self.config.PATIENCE:
                logging.info("Early stopping triggered in GPO phase")
                break
    
    def train_image_and_classifier(self, train_loader: DataLoader, val_loader: DataLoader):
        """图像和分类器训练阶段"""
        logging.info("Starting image and classifier training phase...")
        
        # 冻结LoRA参数
        for name, param in self.model.named_parameters():
            if 'lora' in name:
                param.requires_grad = False
        
        # 训练图像编码器和分类器
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(self.config.NUM_EPOCHS):
            train_loss = self._train_epoch(train_loader, epoch)
            val_loss = self._validate(val_loader, epoch)
            
            self.scheduler.step(val_loss)
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self._save_model('final/best_model.pth')
                patience_counter = 0
            else:
                patience_counter += 1
            
            if patience_counter >= self.config.PATIENCE:
                logging.info("Early stopping triggered in final phase")
                break
    
    def train_grpo(self, train_loader: DataLoader, val_loader: DataLoader):
        """GRPO训练阶段 (Generalized Reward Preferences Optimization)"""
        logging.info("Starting GRPO training phase...")
        self.model.train_mode = 'grpo'
        
        # 加载SFT阶段的最佳模型作为当前模型和参考模型
        self._load_model('sft/best_model.pth')
        
        # 为参考模型创建一个副本
        if self.config.MODEL_CONFIG['grpo']['reference_model'] == 'sft':
            logging.info("Using SFT checkpoint as reference model")
            # 创建参考模型，加载SFT阶段权重但不进行训练
            try:
                reference_model_path = os.path.join(self.config.MODEL_SAVE_DIR, 'sft/best_model.pth')
                if os.path.exists(reference_model_path):
                    # 在模型中设置参考模型
                    self.model.reference_checkpoint = reference_model_path
                    logging.info(f"Set reference model to {reference_model_path}")
                else:
                    logging.warning(f"Reference model path {reference_model_path} not found")
            except Exception as e:
                logging.error(f"Failed to load reference model: {e}")
        
        # 只训练LoRA参数
        for name, param in self.model.named_parameters():
            if 'lora' not in name:
                param.requires_grad = False
            else:
                param.requires_grad = True
                logging.debug(f"Trainable parameter: {name}")
        
        # 更新优化器参数
        # GRPO通常需要小一点的学习率
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = self.config.MODEL_CONFIG.get('grpo', {}).get('learning_rate', 5e-6)
            logging.info(f"GRPO learning rate: {param_group['lr']}")
        
        # 记录训练参数
        beta = self.config.MODEL_CONFIG.get('grpo', {}).get('beta', 0.1)
        logging.info(f"GRPO beta: {beta}")
        
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(self.config.NUM_EPOCHS):
            # 训练一个epoch
            train_loss = self._train_epoch(train_loader, epoch)
            val_loss = self._validate(val_loader, epoch)
            
            # 记录GRPO特定指标
            if hasattr(self.model, 'loss_components'):
                for name, value in self.model.loss_components.items():
                    self.writer.add_scalar(f'GRPO/{name}', value, epoch)
            
            self.scheduler.step(val_loss)
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self._save_model('grpo/best_model.pth')
                patience_counter = 0
            else:
                patience_counter += 1
            
            if patience_counter >= self.config.PATIENCE:
                logging.info("Early stopping triggered in GRPO phase")
                break
            
            # 记录当前学习率
            curr_lr = self.optimizer.param_groups[0]['lr']
            self.writer.add_scalar('GRPO/learning_rate', curr_lr, epoch)
        
        # 记录最终性能
        logging.info(f"GRPO training completed with best validation loss: {best_val_loss:.4f}")
        
        # 加载训练好的GRPO模型
        self._load_model('grpo/best_model.pth')
    
    def _train_epoch(self, train_loader: DataLoader, epoch: int) -> float:
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        
        for batch_idx, batch in enumerate(train_loader):
            # 将数据移到设备
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                    for k, v in batch.items()}
            
            # 前向传播
            with torch.cuda.amp.autocast():
                outputs = self.model(**batch)
                loss = outputs['loss']
            
            # 反向传播
            self.optimizer.zero_grad()
            self.scaler.scale(loss).backward()
            
            # 梯度裁剪
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config.MAX_GRAD_NORM
            )
            
            # 更新参数
            self.scaler.step(self.optimizer)
            self.scaler.update()
            
            total_loss += loss.item()
            
            # 记录训练指标
            if batch_idx % 10 == 0:
                self.writer.add_scalar(
                    f'Loss/train_{self.model.train_mode}',
                    loss.item(),
                    epoch * len(train_loader) + batch_idx
                )
        
        return total_loss / len(train_loader)
    
    def _validate(self, val_loader: DataLoader, epoch: int) -> float:
        """验证模型"""
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for batch in val_loader:
                # 将数据移到设备
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                        for k, v in batch.items()}
                
                # 前向传播
                outputs = self.model(**batch)
                loss = outputs['loss']
                
                total_loss += loss.item()
        
        # 记录验证指标
        avg_loss = total_loss / len(val_loader)
        self.writer.add_scalar(f'Loss/val_{self.model.train_mode}', avg_loss, epoch)
        
        return avg_loss
    
    def _save_model(self, filename: str):
        """保存模型"""
        save_path = self.config.MODEL_SAVE_DIR / filename
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), save_path)
        logging.info(f"Model saved to {save_path}")
    
    def _load_model(self, filename: str):
        """加载模型"""
        load_path = self.config.MODEL_SAVE_DIR / filename
        self.model.load_state_dict(torch.load(load_path))
        logging.info(f"Model loaded from {load_path}") 