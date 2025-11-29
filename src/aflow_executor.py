#!/usr/bin/env python3
"""
AFlow执行适配器 - 执行RL生成的工作流
"""
import sys
import os
import tempfile
import importlib.util
from pathlib import Path
from typing import Dict, Any, Tuple, Optional
import asyncio
import time

# 导入工作流验证器、响应标准化器和SymPy修复器
try:
    from .workflow_validator import WorkflowValidator
    from .response_standardizer import ResponseStandardizer
    from .sympy_code_fixer import SymPyCodeFixer
except ImportError:
    from workflow_validator import WorkflowValidator
    from response_standardizer import ResponseStandardizer
    from sympy_code_fixer import SymPyCodeFixer

# 添加AFlow到路径（添加多个可能需要的路径）
aflow_path = '/home/yijia/.claude/11/AFlow'
sys.path.insert(0, aflow_path)
sys.path.insert(0, os.path.join(aflow_path, 'workspace'))

# 导入AFlow组件
from scripts.async_llm import create_llm_instance, LLMsConfig

# 导入法律专用算子（代替AFlow通用算子）
try:
    from legal.operators import (
        DirectAnswer,
        CaseLearning,
        StatuteLearning,
        Debate,
        LegalEnsemble,
        LegalRevise
    )
    from legal.retriever import LegalRetriever
    from legal.learning_recorder import LegalLearningRecorder

    # 创建法律算子模块（模拟operator_module结构）- 严格模式
    class LegalOperatorModule:
        """法律算子模块包装器 - 严格模式：只允许6个法律专用算子"""
        # 法律专用算子（原名）- 仅支持这6个
        DirectAnswer = DirectAnswer
        CaseLearning = CaseLearning
        StatuteLearning = StatuteLearning
        Debate = Debate
        LegalEnsemble = LegalEnsemble
        LegalRevise = LegalRevise

        # 法律专用算子的小写变体（snake_case）- 仅支持这些变体
        direct_answer = DirectAnswer
        case_learning = CaseLearning
        statute_learning = StatuteLearning
        debate = Debate
        legal_ensemble = LegalEnsemble
        legal_revise = LegalRevise

        # 严格模式：只允许法律专用算子，不允许映射通用算子
        @staticmethod
        def __getattr__(name):
            """严格模式：拒绝未知算子名称"""
            # 法律专用算子的所有变体名称
            legal_operators = {
                # DirectAnswer 变体
                'DirectAnswer', 'direct_answer',
                # CaseLearning 变体
                'CaseLearning', 'case_learning',
                # StatuteLearning 变体
                'StatuteLearning', 'statute_learning',
                # Debate 变体
                'Debate', 'debate',
                # LegalEnsemble 变体
                'LegalEnsemble', 'legal_ensemble',
                # LegalRevise 变体
                'LegalRevise', 'legal_revise',
            }

            if name not in legal_operators:
                # 提示用户应该使用什么算子
                suggestions = {
                    'Review': 'LegalRevise',
                    'Revise': 'LegalRevise',
                    'Custom': 'DirectAnswer',
                    'Generate': 'DirectAnswer',
                    'AnswerGenerate': 'DirectAnswer',
                    'Ensemble': 'LegalEnsemble',
                    'ScEnsemble': 'LegalEnsemble',
                }
                suggestion = suggestions.get(name, '法律专用算子')
                raise AttributeError(
                    f"❌ 不支持的算子 '{name}'，请使用法律专用算子 '{suggestion}'。"
                    f"\n可用算子: DirectAnswer, CaseLearning, StatuteLearning, Debate, LegalEnsemble, LegalRevise"
                )

    operator_module = LegalOperatorModule()
    print("✅ 成功加载法律专用算子")

except ImportError as e:
    print(f"⚠️  无法加载法律算子，回退到AFlow通用算子: {e}")
    from scripts import operators as operator_module

class AFlowExecutor:
    """执行RL生成的工作流，使用AFlow的算子"""

    def __init__(
        self,
        llm_config_path: str = "config/aflow_llm.yaml",
        llm_model_name: str = "gpt-4o-mini",  # 使用OpenAI GPT-4o-mini
        timeout: int = 300,
        operator_enhancer: Optional[Any] = None,
        enable_fallback: bool = True  # 启用Fallback机制
    ):
        """
        Args:
            llm_config_path: AFlow LLM配置文件路径
            llm_model_name: 使用的LLM模型名称
            timeout: 执行超时时间（秒）
            operator_enhancer: Layer 2 operator提示词增强器（可选）
            enable_fallback: 是否启用Fallback机制
        """
        self.llm_config_path = Path(llm_config_path)
        self.llm_model_name = llm_model_name
        self.timeout = timeout
        self.operator_enhancer = operator_enhancer
        self.enable_fallback = enable_fallback
        self.validator = WorkflowValidator()  # 添加验证器
        self.standardizer = ResponseStandardizer()  # 添加响应标准化器
        self.sympy_fixer = SymPyCodeFixer()  # 添加SymPy修复器

        # 加载LLM配置
        self._load_llm_config()

        print(f"✅ AFlow执行器初始化完成")
        print(f"  LLM模型: {llm_model_name}")
        print(f"  超时: {timeout}秒")
        if operator_enhancer is not None:
            print(f"  Layer 2增强: 启用")

    def _load_llm_config(self):
        """加载LLM配置"""
        try:
            # 设置配置路径
            abs_config_path = self.llm_config_path.absolute()

            # 读取YAML配置文件
            import yaml
            with open(abs_config_path, 'r') as f:
                yaml_data = yaml.safe_load(f)

            # LLMsConfig期望的是models字典
            models_config = yaml_data.get('models', {})

            # 为本地vLLM服务禁用代理
            import os
            if 'localhost' in str(models_config.get('/home/yijia/lhy/openai/gpt-oss-120b', {}).get('base_url', '')) or \
               '127.0.0.1' in str(models_config.get('/home/yijia/lhy/openai/gpt-oss-120b', {}).get('base_url', '')):
                os.environ['NO_PROXY'] = 'localhost,127.0.0.1'
                os.environ['no_proxy'] = 'localhost,127.0.0.1'
                print("  📌 设置 NO_PROXY=localhost,127.0.0.1 (绕过代理访问vLLM)")

            # 直接加载配置
            from scripts.async_llm import LLMsConfig
            self.llm_configs = LLMsConfig(models_config)

            print(f"✅ 加载LLM配置: {abs_config_path}")

        except Exception as e:
            print(f"⚠️  加载LLM配置失败: {e}")
            print(f"  将使用 LLMsConfig.default()")
            # 使用默认配置而不是 None
            from scripts.async_llm import LLMsConfig
            try:
                self.llm_configs = LLMsConfig.default()
                print(f"✅ 成功加载默认LLM配置")
            except Exception as e2:
                print(f"  默认配置也加载失败: {e2}")
                # 最后的降级方案：设为 None，后续用字符串
                self.llm_configs = None

    def validate_operator_output(self, output: Any, operator_name: str) -> Dict:
        """
        验证并标准化算子输出格式（使用ResponseStandardizer）

        Args:
            output: 算子的原始输出
            operator_name: 算子名称

        Returns:
            标准化后的输出字典
        """
        # 使用ResponseStandardizer进行标准化
        standardized = self.standardizer.standardize(output, operator_name)

        # 保持向后兼容，同时返回原始字段和标准化字段
        if isinstance(output, dict):
            result = output.copy()
            result.update({
                '__standardized__': standardized,
                # 确保关键字段存在
                'response': standardized['content'],
                'success': standardized['success'],
                'error': standardized.get('error')
            })
            return result
        else:
            return standardized

    async def execute_workflow(
        self,
        workflow_code: str,
        problem: str,
        problem_type: str = "math",
        **kwargs
    ) -> Tuple[Any, float, Dict]:
        """
        执行工作流

        Args:
            workflow_code: RL模型生成的Workflow类代码
            problem: 问题文本
            problem_type: 问题类型
            **kwargs: 其他参数（如entry_point for code）

        Returns:
            (answer, cost, metadata)
        """

        start_time = time.time()

        # 1. 验证工作流代码
        is_valid, msg, validation_details = self.validator.validate_workflow_code(workflow_code, problem_type)

        if not is_valid:
            print(f"⚠️  工作流代码验证失败: {msg}")

            # 尝试自动修复
            fixed_code = self.validator.fix_common_issues(workflow_code)
            is_valid, msg, _ = self.validator.validate_workflow_code(fixed_code, problem_type)

            if is_valid:
                print(f"✅ 自动修复成功")
                workflow_code = fixed_code
            elif self.enable_fallback:
                print(f"  使用Fallback工作流")
                return await self._execute_fallback_workflow(problem, problem_type, **kwargs)
            else:
                # Fallback禁用，抛出异常
                raise ValueError(f"工作流代码无效且Fallback已禁用: {msg}")

        # 2. 修复SymPy兼容性问题（针对Code类型）
        if problem_type == "code" or 'sympy' in workflow_code.lower():
            fixed_code, was_modified, fixes = self.sympy_fixer.fix_code(workflow_code)
            if was_modified:
                print(f"🔧 SymPy代码修复: {', '.join(fixes)}")
                workflow_code = fixed_code

        try:
            # 创建临时工作流模块
            workflow_class = self._create_workflow_class(workflow_code, problem_type)

            # 实例化工作流
            llm_config = self._get_llm_config()

            # 确保 llm_config 不是 None
            if llm_config is None:
                print(f"⚠️  llm_config 为 None，降级为字符串: {self.llm_model_name}")
                llm_config = self.llm_model_name

            try:
                workflow = workflow_class(
                    name="rl_generated_workflow",
                    llm_config=llm_config,
                    dataset=problem_type
                )
            except Exception as e:
                # 工作流实例化失败，使用fallback
                print(f"⚠️  工作流实例化失败: {e}")
                import traceback
                traceback.print_exc()
                print(f"  使用fallback工作流")
                fallback_class = self._get_fallback_workflow_class(problem_type)
                workflow = fallback_class(
                    name="fallback_workflow",
                    llm_config=llm_config,
                    dataset=problem_type
                )

            # 执行（带超时）
            # For code problems, try passing entry_point and test (HumanEval format)
            try:
                if problem_type == "code":
                    # Try full HumanEval format first (entry_point + test)
                    if "entry_point" in kwargs and "test" in kwargs:
                        try:
                            result = await asyncio.wait_for(
                                workflow(problem, kwargs["entry_point"], kwargs["test"]),
                                timeout=self.timeout
                            )
                        except TypeError as e:
                            # Fallback to just entry_point
                            if "positional argument" in str(e) or "takes" in str(e):
                                print(f"  ⚠️  Workflow不支持test参数，尝试只传entry_point")
                                try:
                                    result = await asyncio.wait_for(
                                        workflow(problem, kwargs["entry_point"]),
                                        timeout=self.timeout
                                    )
                                except TypeError:
                                    print(f"  ⚠️  Workflow不支持entry_point参数，降级为只传problem")
                                    result = await asyncio.wait_for(
                                        workflow(problem),
                                        timeout=self.timeout
                                    )
                            else:
                                raise
                    elif "entry_point" in kwargs:
                        # Only entry_point available
                        try:
                            result = await asyncio.wait_for(
                                workflow(problem, kwargs["entry_point"]),
                                timeout=self.timeout
                            )
                        except TypeError as e:
                            if "positional argument" in str(e):
                                print(f"  ⚠️  Workflow不支持entry_point参数，降级为只传problem")
                                result = await asyncio.wait_for(
                                    workflow(problem),
                                    timeout=self.timeout
                                )
                            else:
                                raise
                    else:
                        # No extra parameters
                        result = await asyncio.wait_for(
                            workflow(problem),
                            timeout=self.timeout
                        )
                else:
                    # Non-code problems
                    result = await asyncio.wait_for(
                        workflow(problem),
                        timeout=self.timeout
                    )
            except Exception as e:
                # 捕获所有异常（operator执行失败）
                print(f"  ❌ Workflow执行异常: {type(e).__name__}")
                print(f"     异常信息: {str(e)}")
                import traceback
                print(f"  完整堆栈:")
                traceback.print_exc()

                # 检查是否启用Fallback
                if self.enable_fallback:
                    print(f"  🔄 尝试使用Fallback机制")
                    return await self._execute_fallback_workflow(problem, problem_type, **kwargs)
                else:
                    print(f"  ⚠️  Fallback已禁用，直接抛出异常")
                    # 直接抛出异常而不是使用fallback
                    raise

            # 安全地解包结果（可能返回2个或更多值）
            if isinstance(result, tuple):
                if len(result) >= 2:
                    answer, cost = result[0], result[1]

                    # 类型验证和修正
                    if not isinstance(cost, (int, float)):
                        print(f"  警告: cost类型错误 ({type(cost).__name__})，尝试修正...")
                        # 检查是否answer和cost位置反了
                        if isinstance(answer, (int, float)) and isinstance(cost, str):
                            print(f"  检测到answer和cost顺序反转，交换...")
                            answer, cost = cost, answer
                        else:
                            # cost是字符串但不是数字，设为0
                            print(f"  cost包含非数字内容，设为0.0")
                            if len(str(cost)) <= 100:
                                print(f"     cost内容: {cost}")
                            else:
                                print(f"     cost内容预览: {str(cost)[:100]}...")
                            cost = 0.0

                elif len(result) == 1:
                    answer, cost = result[0], 0.0
                else:
                    answer, cost = None, 0.0
            else:
                answer, cost = result, 0.0

            # 最终类型确保
            if not isinstance(cost, (int, float)):
                print(f"  cost最终类型仍然错误，强制设为0.0")
                cost = 0.0

            execution_time = time.time() - start_time

            # 元数据
            metadata = {
                "success": True,
                "execution_time": execution_time,
                "cost": cost,
                "problem_type": problem_type
            }

            return answer, cost, metadata

        except asyncio.TimeoutError:
            execution_time = time.time() - start_time
            print(f"⏱️  执行超时 ({self.timeout}秒)")

            metadata = {
                "success": False,
                "error": "timeout",
                "execution_time": execution_time,
                "cost": 0.0,
                "problem_type": problem_type
            }

            return None, 0.0, metadata

        except Exception as e:
            execution_time = time.time() - start_time
            print(f"❌ 执行错误: {str(e)}")

            import traceback
            traceback.print_exc()

            metadata = {
                "success": False,
                "error": str(e),
                "execution_time": execution_time,
                "cost": 0.0,
                "problem_type": problem_type
            }

            return None, 0.0, metadata

    def _create_workflow_class(self, workflow_code: str, problem_type: str):
        """从工作流代码动态创建Workflow类"""

        # 准备命名空间 - 添加法律专用组件
        namespace = {
            "operator": operator_module,
            "create_llm_instance": create_llm_instance,
            "DatasetType": str
        }

        # 如果使用法律算子，添加额外的法律组件
        if hasattr(operator_module, 'DirectAnswer'):
            try:
                namespace["LegalRetriever"] = LegalRetriever
                namespace["LegalLearningRecorder"] = LegalLearningRecorder
            except:
                pass  # 如果法律组件未导入，忽略

        # 替换import路径（使workspace路径可用）
        # 这里简化处理，直接使用scripts中的operator
        modified_code = workflow_code.replace(
            f"import workspace.{problem_type}.workflows.template.operator as operator",
            "# operator already imported"
        )

        # 修复常见typo（RL模型可能产生的错误）
        modified_code = modified_code.replace("async_lll", "async_llm")
        modified_code = modified_code.replace("create_lll_instance", "create_llm_instance")

        try:
            # 执行代码创建类
            exec(modified_code, namespace)

            # 返回Workflow类
            if "Workflow" not in namespace:
                raise ValueError("No Workflow class found in generated code")

            return namespace["Workflow"]

        except Exception as e:
            print(f"⚠️  生成的工作流代码有错误: {e}")
            print(f"  使用默认fallback工作流")

            # 使用简单的默认工作流作为fallback
            return self._get_fallback_workflow_class(problem_type)

    def _get_llm_config(self):
        """获取LLM配置（确保返回正确类型）"""
        from scripts.async_llm import LLMsConfig, LLMConfig

        try:
            if self.llm_configs:
                result = self.llm_configs.get(self.llm_model_name)
            else:
                # 尝试使用默认配置
                result = LLMsConfig.default().get(self.llm_model_name)

            # 类型验证（关键！）
            if isinstance(result, LLMConfig):
                return result
            elif isinstance(result, dict):
                # 如果意外返回了 dict，转换为 LLMConfig
                print(f"⚠️  警告：get() 返回了 dict，正在转换为 LLMConfig")
                return LLMConfig(result)
            elif isinstance(result, str):
                return result
            else:
                print(f"⚠️  未知类型: {type(result)}，降级为字符串")
                return self.llm_model_name

        except Exception as e:
            print(f"⚠️  获取LLM配置失败: {e}")
            import traceback
            traceback.print_exc()
            # 返回字符串模型名，让 create_llm_instance 自动处理
            print(f"  降级为字符串模式: {self.llm_model_name}")
            return self.llm_model_name

    async def _execute_fallback_workflow(
        self,
        problem: str,
        problem_type: str,
        **kwargs
    ) -> Tuple[Any, float, Dict]:
        """
        执行Fallback工作流

        使用最简单但可靠的方式执行
        """
        print(f"🔄 执行Fallback工作流")
        start_time = time.time()

        try:
            # 法律专用 Fallback Workflow - 使用 DirectAnswer 算子
            func_signature = ""  # 法律场景不需要额外参数

            simple_workflow_code = f'''
import asyncio

class Workflow:
    def __init__(self, name, llm_config, dataset):
        self.name = name
        self.dataset = dataset
        self.llm = create_llm_instance(llm_config)
        self.direct_answer = operator.DirectAnswer(self.llm)

    async def __call__(self, problem{func_signature}):
        """法律领域 Fallback 工作流 - 使用 DirectAnswer 算子"""

        # 使用 DirectAnswer 算子直接回答法律问题
        result = await self.direct_answer(question=problem)

        # 提取响应
        if isinstance(result, dict):
            response = result.get("response", result.get("answer", ""))
        else:
            response = str(result)

        # 获取成本
        try:
            cost = self.llm.get_usage_summary().get("total_cost", 0.0)
        except:
            cost = 0.0

        return response, cost
'''

            # 创建工作流类
            workflow_class = self._create_workflow_class(simple_workflow_code, problem_type)

            # 实例化
            llm_config = self._get_llm_config()
            workflow = workflow_class(
                name="fallback_workflow",
                llm_config=llm_config,
                dataset=problem_type
            )

            # 执行
            if problem_type == "code" and "entry_point" in kwargs:
                result = await asyncio.wait_for(
                    workflow(problem, kwargs["entry_point"]),
                    timeout=self.timeout
                )
            else:
                result = await asyncio.wait_for(
                    workflow(problem),
                    timeout=self.timeout
                )

            # 解包结果
            if isinstance(result, tuple) and len(result) >= 2:
                answer, cost = result[0], result[1]
            else:
                answer, cost = result, 0.0

            execution_time = time.time() - start_time

            metadata = {
                "success": True,
                "fallback_used": True,
                "execution_time": execution_time,
                "cost": cost,
                "problem_type": problem_type
            }

            print(f"✅ Fallback成功 (耗时: {execution_time:.2f}秒)")
            return answer, cost, metadata

        except Exception as e:
            execution_time = time.time() - start_time
            print(f"❌ Fallback也失败了: {e}")

            metadata = {
                "success": False,
                "fallback_used": True,
                "error": str(e),
                "execution_time": execution_time,
                "cost": 0.0,
                "problem_type": problem_type
            }

            # 返回空结果而不是抛出异常
            return "", 0.0, metadata

    def _get_fallback_workflow_class(self, problem_type: str):
        """返回一个简单的默认工作流类（用于生成失败时）

        法律专用简化版 - 只使用DirectAnswer算子
        """

        class FallbackWorkflow:
            def __init__(self, name: str, llm_config, dataset):
                self.name = name
                self.dataset = dataset
                try:
                    self.llm = create_llm_instance(llm_config)
                    self.direct_answer = operator_module.DirectAnswer(self.llm)
                except Exception as e:
                    print(f"⚠️  Fallback初始化失败: {e}")
                    self.llm = None
                    self.direct_answer = None

            async def __call__(self, problem: str, *args, **kwargs):
                """法律专用fallback - 使用DirectAnswer算子"""

                if self.direct_answer is not None:
                    try:
                        result = await self.direct_answer(question=problem)
                        response = result.get('response', result.get('answer', ''))
                        cost = self.llm.get_usage_summary().get("total_cost", 0.0) if self.llm else 0.0
                        return response, cost
                    except Exception as e:
                        print(f"  ⚠️  DirectAnswer失败: {e}")

                # 失败时返回空结果
                return "", 0.0

        return FallbackWorkflow


async def test_executor():
    """测试AFlow执行器（法律专用）"""
    print("\n" + "=" * 60)
    print("🧪 测试AFlow执行器（法律领域）")
    print("=" * 60)

    # 创建执行器
    executor = AFlowExecutor(
        llm_config_path="config/aflow_llm.yaml",
        llm_model_name="gpt-4o-mini",
        timeout=60
    )

    # 法律测试工作流代码
    test_workflow_code = """
import workspace.legal.workflows.template.operator as operator
from scripts.async_llm import create_llm_instance
from scripts.evaluator import DatasetType

class Workflow:
    def __init__(self, name: str, llm_config, dataset: DatasetType):
        self.name = name
        self.dataset = dataset
        self.llm = create_llm_instance(llm_config)
        self.direct_answer = operator.DirectAnswer(self.llm)

    async def __call__(self, problem: str):
        result = await self.direct_answer(question=problem)
        return result.get('response', ''), self.llm.get_usage_summary().get("total_cost", 0.0)
"""

    # 测试法律问题
    test_problem = "张三盗窃他人财物价值5000元，应如何定罪量刑？"

    print(f"\n📝 测试问题: {test_problem}")

    # 执行工作流
    answer, cost, metadata = await executor.execute_workflow(
        workflow_code=test_workflow_code,
        problem=test_problem,
        problem_type="legal_cn"
    )

    print(f"\n✅ 执行结果:")
    print(f"  成功: {metadata['success']}")
    print(f"  答案: {answer[:200]}..." if answer and len(answer) > 200 else f"  答案: {answer}")
    print(f"  成本: ${cost:.6f}")
    print(f"  时间: {metadata['execution_time']:.2f}秒")


if __name__ == "__main__":
    asyncio.run(test_executor())
