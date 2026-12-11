class ModelEvaluator:
    def __init__(self, model: nn.Module, config: Dict[str, Any]):
        self.model = model
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()
    
    def evaluate(self, test_loader: DataLoader) -> Dict[str, float]:
        """评估模型性能"""
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for batch in test_loader:
                # 将数据移到设备
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                        for k, v in batch.items()}
                
                # 前向传播
                outputs = self.model(**batch)
                
                # 收集预测结果
                preds = (outputs['logits'] > 0).float()
                probs = torch.sigmoid(outputs['logits'])
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(batch['label'].cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
        
        # 计算评估指标
        metrics = self._compute_metrics(
            np.array(all_preds),
            np.array(all_labels),
            np.array(all_probs)
        )
        
        return metrics
    
    def _compute_metrics(self,
                        preds: np.ndarray,
                        labels: np.ndarray,
                        probs: np.ndarray) -> Dict[str, float]:
        """计算评估指标"""
        # 准确率
        accuracy = accuracy_score(labels, preds)
        
        # 精确率、召回率、F1分数
        precision = precision_score(labels, preds)
        recall = recall_score(labels, preds)
        f1 = f1_score(labels, preds)
        
        # ROC曲线下面积
        auroc = roc_auc_score(labels, probs)
        
        # 混淆矩阵
        cm = confusion_matrix(labels, preds)
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'auroc': auroc,
            'confusion_matrix': cm
        }
    
    def predict(self,
                image: torch.Tensor,
                mask: torch.Tensor,
                text: Dict[str, torch.Tensor],
                patient_id: str) -> Dict[str, Any]:
        """单样本预测"""
        # 将数据移到设备
        image = image.to(self.device)
        mask = mask.to(self.device)
        text = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                for k, v in text.items()}
        
        # 前向传播
        with torch.no_grad():
            outputs = self.model(
                image=image,
                mask=mask,
                text=text,
                patient_id=patient_id
            )
        
        # 处理输出
        probs = torch.sigmoid(outputs['logits'])
        pred = (outputs['logits'] > 0).float()
        
        # 获取特征
        features = {
            'image_features': outputs['image_features'].cpu().numpy(),
            'text_features': outputs['text_features'].cpu().numpy(),
            'knowledge_features': outputs['knowledge_features'].cpu().numpy(),
            'fused_features': outputs['fused_features'].cpu().numpy()
        }
        
        return {
            'prediction': pred.item(),
            'probability': probs.item(),
            'features': features
        }
    
    def visualize_attention(self,
                          image: torch.Tensor,
                          mask: torch.Tensor,
                          text: Dict[str, torch.Tensor],
                          patient_id: str) -> Dict[str, np.ndarray]:
        """可视化注意力权重"""
        # 将数据移到设备
        image = image.to(self.device)
        mask = mask.to(self.device)
        text = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                for k, v in text.items()}
        
        # 获取注意力权重
        with torch.no_grad():
            outputs = self.model(
                image=image,
                mask=mask,
                text=text,
                patient_id=patient_id
            )
        
        # 提取注意力权重
        attention_weights = {
            'image_attention': outputs.get('image_attention', None),
            'text_attention': outputs.get('text_attention', None),
            'fusion_attention': outputs.get('fusion_attention', None)
        }
        
        # 处理注意力权重
        processed_weights = {}
        for name, weights in attention_weights.items():
            if weights is not None:
                processed_weights[name] = weights.cpu().numpy()
        
        return processed_weights 