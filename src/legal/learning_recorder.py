#!/usr/bin/env python3
"""
法律学习记录管理器
Legal Learning Recorder - 持久化保存案例学习和法条学习的记录

功能:
1. 记录案例学习过程和结果
2. 记录法条学习过程和结果
3. 查询历史学习记录
4. 生成学习统计报告
"""

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime
import hashlib


class LegalLearningRecorder:
    """法律学习记录管理器"""

    def __init__(self, log_dir: str = "data/legal/learning_logs"):
        """
        初始化学习记录器

        Args:
            log_dir: 学习记录保存目录
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # 分文件记录不同类型的学习
        self.case_log_cn = self.log_dir / "case_learning_cn.jsonl"
        self.case_log_us = self.log_dir / "case_learning_us.jsonl"
        self.statute_log_cn = self.log_dir / "statute_learning_cn.jsonl"
        self.statute_log_us = self.log_dir / "statute_learning_us.jsonl"

        # 索引文件 (用于快速查询)
        self.index_file = self.log_dir / "learning_index.json"
        self._load_index()

    def _load_index(self):
        """加载或创建索引"""
        if self.index_file.exists():
            with open(self.index_file, 'r', encoding='utf-8') as f:
                self.index = json.load(f)
        else:
            self.index = {
                "case_cn_count": 0,
                "case_us_count": 0,
                "statute_cn_count": 0,
                "statute_us_count": 0,
                "last_updated": None,
                "recent_questions": []  # 最近的问题hash,用于去重
            }

    def _save_index(self):
        """保存索引"""
        self.index["last_updated"] = datetime.now().isoformat()
        with open(self.index_file, 'w', encoding='utf-8') as f:
            json.dump(self.index, f, ensure_ascii=False, indent=2)

    def _get_question_hash(self, question: str) -> str:
        """生成问题的hash值"""
        return hashlib.md5(question.encode('utf-8')).hexdigest()[:12]

    def record_case_learning(
        self,
        question: str,
        jurisdiction: str,
        retrieved_cases: List[Dict],
        learning_record: str,
        key_insights: List[str],
        precedent_type: str = "",
        metadata: Optional[Dict] = None
    ) -> Dict:
        """
        记录案例学习

        Args:
            question: 原始问题
            jurisdiction: 管辖区 (CN/US)
            retrieved_cases: 检索到的案例列表
            learning_record: 生成的学习记录
            key_insights: 关键启示列表
            precedent_type: 判例类型
            metadata: 额外元数据

        Returns:
            记录结果信息
        """
        question_hash = self._get_question_hash(question)

        log_entry = {
            "id": f"case_{jurisdiction.lower()}_{int(time.time())}_{question_hash}",
            "type": "case_learning",
            "timestamp": datetime.now().isoformat(),
            "unix_time": time.time(),
            "question": question,
            "question_hash": question_hash,
            "jurisdiction": jurisdiction,
            "retrieved_cases": retrieved_cases,
            "num_cases_retrieved": len(retrieved_cases),
            "learning_record": learning_record,
            "key_insights": key_insights,
            "precedent_type": precedent_type,
            "metadata": metadata or {},
            "record_length": len(learning_record)
        }

        # 选择对应的日志文件
        log_file = self.case_log_cn if jurisdiction == "CN" else self.case_log_us

        # 追加写入
        with open(log_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(log_entry, ensure_ascii=False) + '\n')

        # 更新索引
        if jurisdiction == "CN":
            self.index["case_cn_count"] += 1
        else:
            self.index["case_us_count"] += 1

        # 保持最近100个问题hash
        self.index["recent_questions"].append(question_hash)
        self.index["recent_questions"] = self.index["recent_questions"][-100:]
        self._save_index()

        return {
            "success": True,
            "record_id": log_entry["id"],
            "log_file": str(log_file),
            "jurisdiction": jurisdiction
        }

    def record_statute_learning(
        self,
        question: str,
        jurisdiction: str,
        retrieved_statutes: List[Dict],
        learning_record: str,
        applicable_rules: List[str],
        legal_domain: str = "",
        metadata: Optional[Dict] = None
    ) -> Dict:
        """
        记录法条学习

        Args:
            question: 原始问题
            jurisdiction: 管辖区 (CN/US)
            retrieved_statutes: 检索到的法条列表
            learning_record: 生成的学习记录
            applicable_rules: 适用规则列表
            legal_domain: 法律领域
            metadata: 额外元数据

        Returns:
            记录结果信息
        """
        question_hash = self._get_question_hash(question)

        log_entry = {
            "id": f"statute_{jurisdiction.lower()}_{int(time.time())}_{question_hash}",
            "type": "statute_learning",
            "timestamp": datetime.now().isoformat(),
            "unix_time": time.time(),
            "question": question,
            "question_hash": question_hash,
            "jurisdiction": jurisdiction,
            "retrieved_statutes": retrieved_statutes,
            "num_statutes_retrieved": len(retrieved_statutes),
            "learning_record": learning_record,
            "applicable_rules": applicable_rules,
            "legal_domain": legal_domain,
            "metadata": metadata or {},
            "record_length": len(learning_record)
        }

        # 选择对应的日志文件
        log_file = self.statute_log_cn if jurisdiction == "CN" else self.statute_log_us

        # 追加写入
        with open(log_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(log_entry, ensure_ascii=False) + '\n')

        # 更新索引
        if jurisdiction == "CN":
            self.index["statute_cn_count"] += 1
        else:
            self.index["statute_us_count"] += 1

        self.index["recent_questions"].append(question_hash)
        self.index["recent_questions"] = self.index["recent_questions"][-100:]
        self._save_index()

        return {
            "success": True,
            "record_id": log_entry["id"],
            "log_file": str(log_file),
            "jurisdiction": jurisdiction
        }

    def query_learning_history(
        self,
        jurisdiction: str = "CN",
        learning_type: str = "case",
        limit: int = 100,
        offset: int = 0,
        question_keyword: str = None
    ) -> List[Dict]:
        """
        查询学习历史记录

        Args:
            jurisdiction: 管辖区 (CN/US)
            learning_type: 学习类型 (case/statute)
            limit: 返回记录数量
            offset: 跳过的记录数
            question_keyword: 问题关键词过滤

        Returns:
            学习记录列表
        """
        if learning_type == "case":
            log_file = self.case_log_cn if jurisdiction == "CN" else self.case_log_us
        else:
            log_file = self.statute_log_cn if jurisdiction == "CN" else self.statute_log_us

        if not log_file.exists():
            return []

        history = []
        with open(log_file, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    record = json.loads(line)
                    # 关键词过滤
                    if question_keyword:
                        if question_keyword.lower() not in record.get('question', '').lower():
                            continue
                    history.append(record)

        # 按时间倒序
        history.sort(key=lambda x: x.get('unix_time', 0), reverse=True)

        return history[offset:offset + limit]

    def get_related_learning(
        self,
        question: str,
        jurisdiction: str = "CN",
        max_results: int = 5
    ) -> Dict:
        """
        获取与当前问题相关的历史学习记录
        (基于简单的关键词匹配,后续可以升级为向量检索)

        Args:
            question: 当前问题
            jurisdiction: 管辖区
            max_results: 最大返回数量

        Returns:
            相关的案例学习和法条学习记录
        """
        # 提取问题关键词
        keywords = self._extract_keywords(question, jurisdiction)

        related_cases = []
        related_statutes = []

        # 搜索案例学习记录
        case_history = self.query_learning_history(
            jurisdiction=jurisdiction,
            learning_type="case",
            limit=500
        )
        for record in case_history:
            score = self._calculate_relevance(record.get('question', ''), keywords)
            if score > 0:
                record['relevance_score'] = score
                related_cases.append(record)

        # 搜索法条学习记录
        statute_history = self.query_learning_history(
            jurisdiction=jurisdiction,
            learning_type="statute",
            limit=500
        )
        for record in statute_history:
            score = self._calculate_relevance(record.get('question', ''), keywords)
            if score > 0:
                record['relevance_score'] = score
                related_statutes.append(record)

        # 排序并返回
        related_cases.sort(key=lambda x: x['relevance_score'], reverse=True)
        related_statutes.sort(key=lambda x: x['relevance_score'], reverse=True)

        return {
            "related_cases": related_cases[:max_results],
            "related_statutes": related_statutes[:max_results],
            "search_keywords": keywords
        }

    def _extract_keywords(self, text: str, jurisdiction: str) -> List[str]:
        """提取关键词"""
        # 简单实现:分词并过滤停用词
        if jurisdiction == "CN":
            # 中文:按常见分隔符分割
            import re
            words = re.split(r'[，。？！、；：\s]+', text)
            stopwords = {'的', '了', '是', '在', '和', '与', '或', '等', '对', '于', '为', '被', '将', '把', '向', '从', '到'}
        else:
            words = text.lower().split()
            stopwords = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might', 'must', 'can', 'to', 'of', 'in', 'for', 'on', 'with', 'at', 'by', 'from', 'as', 'into', 'through', 'during', 'before', 'after', 'above', 'below', 'between', 'under', 'again', 'further', 'then', 'once', 'here', 'there', 'when', 'where', 'why', 'how', 'all', 'each', 'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so', 'than', 'too', 'very', 'just', 'and', 'but', 'if', 'or', 'because', 'until', 'while', 'although', 'though', 'this', 'that', 'these', 'those'}

        keywords = [w for w in words if len(w) > 1 and w not in stopwords]
        return keywords[:20]  # 最多20个关键词

    def _calculate_relevance(self, text: str, keywords: List[str]) -> float:
        """计算相关度分数"""
        if not text or not keywords:
            return 0.0

        text_lower = text.lower()
        matches = sum(1 for kw in keywords if kw.lower() in text_lower)
        return matches / len(keywords) if keywords else 0.0

    def get_statistics(self) -> Dict:
        """
        获取学习记录统计信息

        Returns:
            统计信息字典
        """
        stats = {
            "case_learning": {
                "cn": self.index.get("case_cn_count", 0),
                "us": self.index.get("case_us_count", 0)
            },
            "statute_learning": {
                "cn": self.index.get("statute_cn_count", 0),
                "us": self.index.get("statute_us_count", 0)
            },
            "total": (
                self.index.get("case_cn_count", 0) +
                self.index.get("case_us_count", 0) +
                self.index.get("statute_cn_count", 0) +
                self.index.get("statute_us_count", 0)
            ),
            "last_updated": self.index.get("last_updated"),
            "log_directory": str(self.log_dir)
        }

        # 计算实际文件大小
        for log_file in [self.case_log_cn, self.case_log_us, self.statute_log_cn, self.statute_log_us]:
            if log_file.exists():
                stats[f"{log_file.stem}_size_kb"] = round(log_file.stat().st_size / 1024, 2)

        return stats

    def export_learning_summary(
        self,
        jurisdiction: str = "CN",
        output_file: str = None
    ) -> str:
        """
        导出学习摘要报告

        Args:
            jurisdiction: 管辖区
            output_file: 输出文件路径 (可选)

        Returns:
            摘要报告内容
        """
        case_history = self.query_learning_history(
            jurisdiction=jurisdiction,
            learning_type="case",
            limit=100
        )
        statute_history = self.query_learning_history(
            jurisdiction=jurisdiction,
            learning_type="statute",
            limit=100
        )

        # 生成报告
        report_lines = [
            f"# 法律学习记录摘要报告 ({jurisdiction})",
            f"生成时间: {datetime.now().isoformat()}",
            "",
            f"## 案例学习记录 ({len(case_history)}条)",
            ""
        ]

        for i, record in enumerate(case_history[:10]):
            report_lines.extend([
                f"### {i+1}. {record.get('question', '')[:50]}...",
                f"- 时间: {record.get('timestamp')}",
                f"- 检索案例数: {record.get('num_cases_retrieved', 0)}",
                f"- 判例类型: {record.get('precedent_type', 'N/A')}",
                f"- 关键启示: {', '.join(record.get('key_insights', [])[:3])}",
                ""
            ])

        report_lines.extend([
            f"## 法条学习记录 ({len(statute_history)}条)",
            ""
        ])

        for i, record in enumerate(statute_history[:10]):
            report_lines.extend([
                f"### {i+1}. {record.get('question', '')[:50]}...",
                f"- 时间: {record.get('timestamp')}",
                f"- 检索法条数: {record.get('num_statutes_retrieved', 0)}",
                f"- 法律领域: {record.get('legal_domain', 'N/A')}",
                f"- 适用规则: {', '.join(record.get('applicable_rules', [])[:3])}",
                ""
            ])

        report = "\n".join(report_lines)

        if output_file:
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(report)

        return report


# 便捷函数
def get_recorder(log_dir: str = None) -> LegalLearningRecorder:
    """获取学习记录器实例"""
    if log_dir:
        return LegalLearningRecorder(log_dir)
    return LegalLearningRecorder()
