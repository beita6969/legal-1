#!/usr/bin/env python3
"""
法律任务奖励计算
Legal Task Reward Computation

多维度奖励:
- 法律依据准确性 (35%)
- 推理逻辑质量 (25%)
- 罪名/结论正确性 (20%)
- 答案完整性 (20%)

5档细粒度奖励: [0.0, 0.2, 0.4, 0.7, 1.0]
"""

import re
from typing import Dict, List, Optional, Any, Tuple, Set
from collections import Counter


class LegalRewardComputer:
    """法律任务奖励计算器"""

    # 奖励权重
    WEIGHTS = {
        'legal_basis': 0.35,      # 法律依据准确性
        'reasoning': 0.25,         # 推理逻辑质量
        'conclusion': 0.20,        # 结论正确性
        'completeness': 0.20       # 答案完整性
    }

    # 5档奖励值
    REWARD_LEVELS = [0.0, 0.2, 0.4, 0.7, 1.0]

    # ⭐ 罪名归一化映射 (支持模糊匹配)
    CHARGE_NORMALIZATION = {
        '盗窃': [r'盗窃罪?', r'窃取', r'盗窃财物'],
        '故意伤害': [r'故意伤害罪?', r'伤害他人身体'],
        '抢劫': [r'抢劫罪?', r'抢夺'],
        '诈骗': [r'诈骗罪?', r'骗取'],
        '贩卖毒品': [r'贩卖毒品罪?', r'贩毒', r'贩卖.*毒品'],
        '交通肇事': [r'交通肇事罪?', r'肇事'],
        '危险驾驶': [r'危险驾驶罪?', r'醉驾', r'酒驾'],
        '走私': [r'走私.*罪?', r'走私普通货物'],
        '受贿': [r'受贿罪?', r'收受.*贿赂'],
        '贪污': [r'贪污罪?', r'贪污.*公款'],
        # 可扩展更多罪名
    }

    # ⭐ 法条格式映射 (支持多种引用格式)
    ARTICLE_PATTERNS = [
        r'《[^》]+》[第]?\d+[条款]?',           # 《刑法》第264条
        r'[刑民行诉商][法典][第]?\d+[条款]?',    # 刑法第264条
        r'[刑民行诉商][法典]\s*\d+\s*[条款]?',  # 刑法264条
        r'第\s*\d+\s*条',                      # 第264条
    ]

    def __init__(self, llm=None):
        """
        Args:
            llm: LLM实例用于LLM-as-Judge评估
        """
        self.llm = llm

    async def compute_reward(
        self,
        answer: str,
        ground_truth: Dict,
        task_type: str,
        jurisdiction: str = "CN",
        question: str = "",
        use_f1_eval: bool = True,
        use_llm_judge: bool = False
    ) -> Tuple[float, Dict]:
        """
        计算法律任务奖励

        Args:
            answer: 模型生成的答案
            ground_truth: 标准答案/参考信息
            task_type: 任务类型
            jurisdiction: 管辖区
            question: 原始问题
            use_f1_eval: 是否使用F1评估 (⭐推荐)
            use_llm_judge: 是否使用LLM Judge (⭐可选)

        Returns:
            (reward, details): 奖励值和详细评分
        """
        # ⭐ 计算F1评估指标
        f1_metrics = None
        if use_f1_eval and task_type == 'case_prediction':
            f1_metrics = self.compute_element_wise_f1(answer, ground_truth, jurisdiction)

        # ⭐ 计算LLM Judge评分
        llm_judge_scores = None
        if use_llm_judge:
            llm_judge_scores = await self.compute_llm_judge_score(
                answer, ground_truth, question, jurisdiction
            )

        # 计算各维度得分
        scores = {}

        # 1. 法律依据准确性
        scores['legal_basis'] = await self._evaluate_legal_basis(
            answer, ground_truth, jurisdiction
        )

        # 2. 推理逻辑质量
        scores['reasoning'] = await self._evaluate_reasoning(
            answer, question, jurisdiction
        )

        # 3. 结论正确性 (⭐ 可选用F1替代)
        if use_f1_eval and f1_metrics:
            # 使用F1分数计算结论得分
            charge_f1 = f1_metrics['charge']['f1']
            article_f1 = f1_metrics['article']['f1']
            sentencing_acc = f1_metrics['sentencing']['accuracy']
            scores['conclusion'] = 0.4 * charge_f1 + 0.35 * article_f1 + 0.25 * sentencing_acc
        else:
            # 原有方法
            scores['conclusion'] = self._evaluate_conclusion(
                answer, ground_truth, task_type, jurisdiction
            )

        # 4. 答案完整性
        scores['completeness'] = self._evaluate_completeness(
            answer, task_type, jurisdiction
        )

        # 加权计算总分
        total_score = sum(
            scores[dim] * self.WEIGHTS[dim]
            for dim in scores
        )

        # 映射到5档奖励
        reward = self._map_to_reward_level(total_score)

        details = {
            'dimension_scores': scores,
            'weighted_total': total_score,
            'final_reward': reward,
            'jurisdiction': jurisdiction,
            'task_type': task_type
        }

        # ⭐ 添加F1指标到详情
        if f1_metrics:
            details['f1_metrics'] = f1_metrics

        # ⭐ 添加LLM Judge评分到详情
        if llm_judge_scores:
            details['llm_judge_scores'] = llm_judge_scores

        return reward, details

    async def _evaluate_legal_basis(
        self,
        answer: str,
        ground_truth: Dict,
        jurisdiction: str
    ) -> float:
        """
        评估法律依据准确性

        检查:
        - CN: 法条引用是否匹配 (《刑法》第264条)
        - US: 判例/法规引用是否正确 (18 U.S.C. § 1341)
        """
        gt_articles = ground_truth.get('articles', [])
        if not gt_articles:
            gt_articles = ground_truth.get('applicable_statutes', [])

        if not gt_articles:
            # 无标准答案参考，使用LLM评估
            if self.llm:
                return await self._llm_evaluate_legal_basis(answer, jurisdiction)
            return 0.5  # 默认中等分

        # 提取答案中的法律引用
        cited_articles = self._extract_legal_citations(answer, jurisdiction)

        if not cited_articles:
            return 0.0  # 无引用

        # 计算匹配度
        gt_set = set(str(a).lower() for a in gt_articles)
        cited_set = set(str(a).lower() for a in cited_articles)

        # Jaccard相似度
        intersection = len(gt_set & cited_set)
        union = len(gt_set | cited_set)

        if union == 0:
            return 0.0

        similarity = intersection / union

        # 精确匹配加分
        exact_matches = len([c for c in cited_articles if any(
            str(g).lower() in str(c).lower() or str(c).lower() in str(g).lower()
            for g in gt_articles
        )])

        bonus = min(0.2, exact_matches * 0.1)

        return min(1.0, similarity + bonus)

    async def _llm_evaluate_legal_basis(self, answer: str, jurisdiction: str) -> float:
        """使用LLM评估法律依据"""
        if not self.llm:
            return 0.5

        if jurisdiction == "CN":
            prompt = f"""请评估以下法律回答中的法律依据引用质量（0-10分）：

{answer}

评分标准：
- 10分：法条引用完全正确，格式规范（《法律名》第X条）
- 7分：引用基本正确，有小错误
- 4分：引用不完整或部分错误
- 0分：无引用或完全错误

只输出分数（0-10的整数）："""
        else:
            prompt = f"""Rate the legal citation quality in this answer (0-10):

{answer}

Criteria:
- 10: Perfect citations in Bluebook format
- 7: Mostly correct with minor errors
- 4: Incomplete or partially incorrect
- 0: No citations or completely wrong

Output only the score (integer 0-10):"""

        try:
            response = await self.llm.aask(msg=prompt)
            score = int(re.search(r'\d+', response).group())
            return min(1.0, score / 10.0)
        except:
            return 0.5

    async def _evaluate_reasoning(
        self,
        answer: str,
        question: str,
        jurisdiction: str
    ) -> float:
        """
        评估推理逻辑质量

        使用LLM-as-Judge或基于规则评估
        """
        # 基本检查
        length_score = min(1.0, len(answer) / 500)  # 至少500字符

        # 结构检查
        structure_score = 0.0
        if jurisdiction == "CN":
            structure_markers = ['首先', '其次', '因此', '综上', '根据', '依据', '本案']
        else:
            structure_markers = ['first', 'second', 'therefore', 'accordingly', 'pursuant', 'holding']

        found_markers = sum(1 for m in structure_markers if m.lower() in answer.lower())
        structure_score = min(1.0, found_markers / 3)

        # LLM评估（如果可用）
        if self.llm:
            llm_score = await self._llm_evaluate_reasoning(answer, question, jurisdiction)
            return 0.3 * length_score + 0.2 * structure_score + 0.5 * llm_score

        return 0.5 * length_score + 0.5 * structure_score

    async def _llm_evaluate_reasoning(self, answer: str, question: str, jurisdiction: str) -> float:
        """使用LLM评估推理质量"""
        if jurisdiction == "CN":
            prompt = f"""评估以下法律推理的逻辑质量（0-10分）：

问题：{question[:200]}

回答：{answer[:1000]}

评分标准：
- 逻辑连贯性
- 论证充分性
- 法律推理规范性

只输出分数："""
        else:
            prompt = f"""Rate the legal reasoning quality (0-10):

Question: {question[:200]}

Answer: {answer[:1000]}

Criteria:
- Logical coherence
- Argument sufficiency
- Legal reasoning standards

Output only the score:"""

        try:
            response = await self.llm.aask(msg=prompt)
            score = int(re.search(r'\d+', response).group())
            return min(1.0, score / 10.0)
        except:
            return 0.5

    def _evaluate_conclusion(
        self,
        answer: str,
        ground_truth: Dict,
        task_type: str,
        jurisdiction: str
    ) -> float:
        """
        评估结论正确性

        根据任务类型使用不同评估方法
        """
        if task_type == 'case_prediction':
            return self._evaluate_case_prediction(answer, ground_truth, jurisdiction)
        elif task_type == 'statute_qa':
            return self._evaluate_statute_qa(answer, ground_truth)
        elif task_type == 'document_gen':
            return self._evaluate_document_gen(answer, ground_truth)
        else:  # consultation
            return self._evaluate_consultation(answer, ground_truth)

    def _evaluate_case_prediction(
        self,
        answer: str,
        ground_truth: Dict,
        jurisdiction: str
    ) -> float:
        """
        评估案件预测结果

        CN: 罪名、法条、刑期匹配
        US: Holding匹配
        """
        score = 0.0

        if jurisdiction == "CN":
            # 罪名匹配
            gt_charges = ground_truth.get('charges', [])
            if gt_charges:
                charge_match = any(
                    charge in answer for charge in gt_charges
                )
                if charge_match:
                    score += 0.5

            # 法条匹配
            gt_articles = ground_truth.get('articles', [])
            if gt_articles:
                article_match = any(
                    str(art) in answer for art in gt_articles
                )
                if article_match:
                    score += 0.3

            # 量刑匹配（如有）
            sentence = ground_truth.get('sentence', {})
            if sentence:
                # 简化：只检查是否提及刑期
                if '年' in answer or '月' in answer or '有期徒刑' in answer:
                    score += 0.2

        else:  # US
            # Holding匹配
            gt_holding = ground_truth.get('correct_holding', '')
            gt_answer = ground_truth.get('answer', '')

            if gt_holding and gt_holding.lower() in answer.lower():
                score = 1.0
            elif gt_answer and gt_answer.lower() in answer.lower():
                score = 0.8
            else:
                # 部分匹配
                gt_text = gt_holding or gt_answer
                if gt_text:
                    gt_words = set(gt_text.lower().split())
                    answer_words = set(answer.lower().split())
                    overlap = len(gt_words & answer_words) / max(len(gt_words), 1)
                    score = overlap * 0.6

        return min(1.0, score)

    def _evaluate_statute_qa(self, answer: str, ground_truth: Dict) -> float:
        """评估法条问答结果"""
        gt_answer = ground_truth.get('answer', '')

        if not gt_answer:
            return 0.5

        # 简单文本匹配
        gt_lower = gt_answer.lower()
        answer_lower = answer.lower()

        if gt_lower in answer_lower:
            return 1.0

        # 关键词匹配
        gt_words = set(gt_lower.split())
        answer_words = set(answer_lower.split())
        overlap = len(gt_words & answer_words) / max(len(gt_words), 1)

        return min(1.0, overlap)

    def _evaluate_document_gen(self, answer: str, ground_truth: Dict) -> float:
        """评估法律文书生成结果"""
        # 检查文书基本要素
        required_elements = [
            '原告', '被告', '诉讼请求', '事实与理由',  # CN
            'plaintiff', 'defendant', 'prayer', 'facts'  # US
        ]

        found = sum(1 for e in required_elements if e.lower() in answer.lower())
        return min(1.0, found / 4)

    def _evaluate_consultation(self, answer: str, ground_truth: Dict) -> float:
        """评估法律咨询结果"""
        gt_answer = ground_truth.get('answer', '')

        if not gt_answer:
            # 无标准答案，检查答案质量
            if len(answer) > 200:
                return 0.6
            elif len(answer) > 100:
                return 0.4
            else:
                return 0.2

        # 语义相似度（简化版）
        gt_words = set(gt_answer.lower().split())
        answer_words = set(answer.lower().split())
        overlap = len(gt_words & answer_words) / max(len(gt_words), 1)

        return min(1.0, overlap * 1.2)

    def _evaluate_completeness(
        self,
        answer: str,
        task_type: str,
        jurisdiction: str
    ) -> float:
        """
        评估答案完整性

        检查是否包含必要的法律要素
        """
        completeness_checklist = {
            'case_prediction': {
                'CN': ['罪名', '法条', '量刑', '理由'],
                'US': ['charge', 'statute', 'holding', 'reasoning']
            },
            'statute_qa': {
                'CN': ['法条', '解释', '适用'],
                'US': ['statute', 'interpretation', 'application']
            },
            'document_gen': {
                'CN': ['原告', '被告', '请求', '理由', '证据'],
                'US': ['plaintiff', 'defendant', 'relief', 'facts', 'evidence']
            },
            'consultation': {
                'CN': ['建议', '依据', '风险'],
                'US': ['advice', 'authority', 'risk']
            }
        }

        checklist = completeness_checklist.get(task_type, {}).get(jurisdiction, [])

        if not checklist:
            return 0.5

        found = sum(1 for item in checklist if item.lower() in answer.lower())
        return found / len(checklist)

    # ========== ⭐ 新增: F1评估方法 ==========

    def _extract_charges_fuzzy(self, text: str) -> Set[str]:
        """
        模糊提取罪名 (支持归一化匹配)

        示例:
        - "盗窃罪" -> "盗窃"
        - "故意伤害他人身体" -> "故意伤害"
        """
        extracted = set()
        text_lower = text.lower()

        for charge_base, patterns in self.CHARGE_NORMALIZATION.items():
            for pattern in patterns:
                if re.search(pattern, text_lower):
                    extracted.add(charge_base)
                    break  # 找到一个匹配即可

        return extracted

    def _extract_articles_fuzzy(self, text: str) -> Set[str]:
        """
        模糊提取法条 (支持多种格式)

        示例:
        - "《中华人民共和国刑法》第264条" -> "刑法第264条"
        - "刑法264条" -> "刑法第264条"
        """
        extracted = set()

        for pattern in self.ARTICLE_PATTERNS:
            matches = re.findall(pattern, text)
            for match in matches:
                # 归一化: 提取数字
                numbers = re.findall(r'\d+', match)
                if numbers:
                    # 统一格式为 "法名第X条"
                    if '刑' in match:
                        extracted.add(f'刑法第{numbers[0]}条')
                    elif '民' in match:
                        extracted.add(f'民法第{numbers[0]}条')
                    else:
                        extracted.add(f'第{numbers[0]}条')

        return extracted

    def _compute_f1_score(
        self,
        predicted: Set[str],
        ground_truth: Set[str],
        mode: str = 'micro'
    ) -> Tuple[float, float, float]:
        """
        计算F1分数 (Micro/Macro)

        Args:
            predicted: 预测的标签集合
            ground_truth: 真实标签集合
            mode: 'micro' 或 'macro'

        Returns:
            (precision, recall, f1)
        """
        if not ground_truth and not predicted:
            return 1.0, 1.0, 1.0  # 都为空视为完全正确

        if not ground_truth or not predicted:
            return 0.0, 0.0, 0.0  # 一方为空则为0

        # Micro模式: 直接计算集合的交并比
        tp = len(predicted & ground_truth)  # 真阳性
        fp = len(predicted - ground_truth)  # 假阳性
        fn = len(ground_truth - predicted)  # 假阴性

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        return precision, recall, f1

    def compute_element_wise_f1(
        self,
        answer: str,
        ground_truth: Dict,
        jurisdiction: str = "CN"
    ) -> Dict[str, Dict[str, float]]:
        """
        ⭐ Element-wise F1 评估

        分别计算:
        1. 罪名F1 (Charge F1)
        2. 法条F1 (Article F1)
        3. 量刑准确性 (Sentencing Accuracy)

        Returns:
            {
                'charge': {'precision': 0.8, 'recall': 0.9, 'f1': 0.85},
                'article': {'precision': 0.7, 'recall': 0.8, 'f1': 0.75},
                'sentencing': {'accuracy': 0.6}
            }
        """
        results = {}

        # 1. 罪名F1
        gt_charges = set(ground_truth.get('charges', []))
        pred_charges = self._extract_charges_fuzzy(answer)

        charge_p, charge_r, charge_f1 = self._compute_f1_score(pred_charges, gt_charges)
        results['charge'] = {
            'precision': charge_p,
            'recall': charge_r,
            'f1': charge_f1,
            'predicted': list(pred_charges),
            'ground_truth': list(gt_charges)
        }

        # 2. 法条F1
        gt_articles_raw = ground_truth.get('articles', [])
        gt_articles = set()
        for art in gt_articles_raw:
            # 归一化ground truth中的法条
            numbers = re.findall(r'\d+', str(art))
            if numbers:
                gt_articles.add(f'刑法第{numbers[0]}条')  # 默认刑法

        pred_articles = self._extract_articles_fuzzy(answer)

        article_p, article_r, article_f1 = self._compute_f1_score(pred_articles, gt_articles)
        results['article'] = {
            'precision': article_p,
            'recall': article_r,
            'f1': article_f1,
            'predicted': list(pred_articles),
            'ground_truth': list(gt_articles)
        }

        # 3. 量刑准确性 (简化评估)
        sentence_gt = ground_truth.get('sentence', {})
        if sentence_gt:
            sentence_acc = self._evaluate_sentencing(answer, sentence_gt)
            results['sentencing'] = {'accuracy': sentence_acc}
        else:
            results['sentencing'] = {'accuracy': 0.0}

        return results

    def _evaluate_sentencing(self, answer: str, sentence_gt: Dict) -> float:
        """
        评估量刑准确性

        检查:
        - 有期徒刑月数是否接近
        - 罚金是否提及
        """
        score = 0.0

        # 提取答案中的月数
        months_in_answer = []
        # 匹配 "X年" 和 "X个月"
        year_matches = re.findall(r'(\d+)\s*年', answer)
        month_matches = re.findall(r'(\d+)\s*个?月', answer)

        for year in year_matches:
            months_in_answer.append(int(year) * 12)
        for month in month_matches:
            months_in_answer.append(int(month))

        # Ground truth中的月数
        gt_months = sentence_gt.get('imprisonment_months', 0)

        if months_in_answer and gt_months > 0:
            # 找到最接近的月数
            closest = min(months_in_answer, key=lambda x: abs(x - gt_months))
            # 允许20%误差
            error_rate = abs(closest - gt_months) / gt_months
            if error_rate < 0.2:
                score += 0.7  # 月数接近
            elif error_rate < 0.5:
                score += 0.4

        # 罚金检查
        gt_fine = sentence_gt.get('fine', 0)
        if gt_fine > 0:
            if '罚金' in answer or '罚款' in answer:
                score += 0.3
        elif '罚金' not in answer and '罚款' not in answer:
            score += 0.3  # 不应提及罚金时确实没提

        return min(1.0, score)

    async def compute_llm_judge_score(
        self,
        answer: str,
        ground_truth: Dict,
        question: str = "",
        jurisdiction: str = "CN"
    ) -> Dict[str, float]:
        """
        ⭐ LLM-as-Judge 多维度评分

        使用GPT-4o-mini评估:
        1. 罪名判断准确性 (Charge Accuracy)
        2. 法律依据完整性 (Legal Basis Completeness)
        3. 推理逻辑清晰度 (Reasoning Clarity)
        4. 量刑建议合理性 (Sentencing Rationality)
        5. 文本专业规范性 (Professional Standards)

        Returns:
            {
                'charge_accuracy': 8.5/10,
                'legal_completeness': 7.0/10,
                'reasoning_clarity': 9.0/10,
                'sentencing_rationality': 6.5/10,
                'professional_standards': 8.0/10,
                'overall_score': 7.8/10
            }
        """
        if not self.llm:
            return {
                'charge_accuracy': 0.5,
                'legal_completeness': 0.5,
                'reasoning_clarity': 0.5,
                'sentencing_rationality': 0.5,
                'professional_standards': 0.5,
                'overall_score': 0.5
            }

        # 构建评估Prompt
        if jurisdiction == "CN":
            prompt = f"""请作为法律专家评估以下案件分析的质量。

【案件问题】
{question[:500] if question else '（未提供）'}

【标准答案参考】
罪名: {ground_truth.get('charges', [])}
法条: {ground_truth.get('articles', [])}
刑期: {ground_truth.get('sentence', {})}

【模型生成答案】
{answer[:2000]}

请从以下5个维度评分（每项0-10分）：

1. 罪名判断准确性: 罪名是否正确?
2. 法律依据完整性: 法条引用是否完整、准确?
3. 推理逻辑清晰度: 推理过程是否清晰、连贯?
4. 量刑建议合理性: 刑期建议是否合理?
5. 文本专业规范性: 表达是否符合法律文书规范?

请严格按照以下JSON格式输出（只输出JSON，不要其他内容）：
{{
  "charge_accuracy": 8.5,
  "legal_completeness": 7.0,
  "reasoning_clarity": 9.0,
  "sentencing_rationality": 6.5,
  "professional_standards": 8.0
}}"""
        else:  # US
            prompt = f"""Evaluate the following legal analysis as an expert.

【Question】
{question[:500] if question else '(Not provided)'}

【Ground Truth】
{ground_truth}

【Model Answer】
{answer[:2000]}

Rate on 5 dimensions (0-10):

1. Legal accuracy
2. Citation completeness
3. Reasoning clarity
4. Conclusion rationality
5. Professional standards

Output JSON only:
{{
  "charge_accuracy": 8.5,
  "legal_completeness": 7.0,
  "reasoning_clarity": 9.0,
  "sentencing_rationality": 6.5,
  "professional_standards": 8.0
}}"""

        try:
            response = await self.llm.aask(msg=prompt)
            # 提取JSON
            import json
            json_match = re.search(r'\{[^}]+\}', response, re.DOTALL)
            if json_match:
                scores = json.loads(json_match.group())
                # 归一化到0-1
                for key in scores:
                    scores[key] = scores[key] / 10.0
                # 计算总分
                scores['overall_score'] = sum(scores.values()) / len(scores)
                return scores
        except Exception as e:
            print(f"⚠️ LLM Judge评估失败: {e}")

        # 默认返回中等分数
        return {
            'charge_accuracy': 0.5,
            'legal_completeness': 0.5,
            'reasoning_clarity': 0.5,
            'sentencing_rationality': 0.5,
            'professional_standards': 0.5,
            'overall_score': 0.5
        }

    def _extract_legal_citations(self, text: str, jurisdiction: str) -> List[str]:
        """提取法律引用"""
        citations = []

        if jurisdiction == "CN":
            # 匹配《xxx》第xxx条
            pattern = r'《[^》]+》[第]?\d+[条款]?'
            citations = re.findall(pattern, text)

            # 匹配 刑法第xxx条
            pattern2 = r'[刑民行诉][法典][第]\d+[条款]?'
            citations.extend(re.findall(pattern2, text))

        else:  # US
            # 匹配 X U.S.C. § XXXX
            pattern = r'\d+\s*U\.S\.C\.\s*§\s*\d+'
            citations = re.findall(pattern, text)

            # 匹配案例引用 XXX v. XXX
            pattern2 = r'[A-Z][a-z]+\s+v\.\s+[A-Z][a-z]+'
            citations.extend(re.findall(pattern2, text))

        return citations

    def _map_to_reward_level(self, score: float) -> float:
        """将分数映射到5档奖励"""
        if score >= 0.9:
            return 1.0
        elif score >= 0.7:
            return 0.7
        elif score >= 0.5:
            return 0.4
        elif score >= 0.3:
            return 0.2
        else:
            return 0.0


def test_reward_computer():
    """测试奖励计算器"""
    print("\n" + "="*60)
    print("🧪 测试法律奖励计算器")
    print("="*60)

    computer = LegalRewardComputer()

    # 测试CN案例
    cn_answer = """根据案情分析，被告人张某的行为构成盗窃罪。
    依据《刑法》第264条规定，盗窃公私财物，数额较大的，处三年以下有期徒刑。
    本案中，张某盗窃财物价值5000元，属于数额较大，建议判处有期徒刑一年。"""

    cn_gt = {
        'charges': ['盗窃罪'],
        'articles': ['刑法第264条'],
        'sentence': {'imprisonment_months': 12}
    }

    # 同步测试各维度
    legal_basis = computer._extract_legal_citations(cn_answer, "CN")
    print(f"\n📋 提取的法律引用: {legal_basis}")

    completeness = computer._evaluate_completeness(cn_answer, 'case_prediction', 'CN')
    print(f"📊 完整性评分: {completeness:.2f}")

    conclusion = computer._evaluate_case_prediction(cn_answer, cn_gt, 'CN')
    print(f"📊 结论评分: {conclusion:.2f}")


if __name__ == "__main__":
    test_reward_computer()
