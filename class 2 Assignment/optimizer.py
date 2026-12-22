import numpy as np
import operator
from agent import Agent
from logger import Logger
from typing import Union, List, Tuple, Dict

class Optimizer:

    EPSILON = 10E-10
    SUPPORTED_MODES = ["process", "thread", "swarm", "single"]
    AVAILABLE_MODES = ["process", "thread", "swarm"]
    PARALLEL_MODES = ["process", "thread"]
    SUPPORTED_ARRAYS = [list, tuple, np.ndarray]

    def __init__(self, **kwargs):
        super(Optimizer, self).__init__()
        self.epoch, self.pop_size = None, None
        self.mode, self.n_workers, self.name = None, None, None
        self.pop, self.g_best, self.g_worst = None, Agent(), None
        self.problem, self.logger, self.history = None, None, None
        self.__set_keyword_arguments(kwargs)
        self.validator = validator(log_to="console", log_file=None)

        if self.name is None: 
            self.name = self.__class__.__name__
            self.sort_flag = False
            self.nfc_counter = -1
            self.parameters, self.params_name_ordered = {}, None
            self.is_parallelizable = None

    def __set_keyword_arguments(self, kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)

    def set_parameters(self, parameters: Union[List, Tuple, Dict]) -> None:
        if type(parameters) in (list, tuple):
            self.params_name_ordered = tuple(parameters)
            self.parameters = {}
            for name in parameters:
                self.parameters[name] = self.__dict__[name]

        if type(parameters) is dict:
            valid_para_names = set(self.parameters.keys())
            new_para_names = set(parameters.keys())
            if new_para_names.issubset(valid_para_names):
                for key, value in parameters.items():
                    setattr(self, key, value)
                    self.parameters[key] = value
            else:
                raise ValueError(f"Invalid input parameters: {new_para_names} for {self.get_name()} optimizer. "
                                 f"Valid parameters are: {valid_para_names}")

    def get_parameters(self) -> Dict:
        return self.parameters

    def get_attributes(self) -> Dict:
        return self.__dict__

    def get_name(self) -> str:
        return self.name

    def __str__(self):
        temp = ""
        for key in self.params_name_ordered:
            temp += f"{key}={self.parameters[key]}, "
        temp = temp[:-2]
        return f"{self.__class__.__name__}({temp})"

    def initialize_variables(self):
        pass

    def before_initialization(self, starting_solutions : Union[List, Tuple, np.ndarray] = None)-> None:
        if starting_solutions is None:
            pass
        elif type(starting_solutions) in self.SUPPORTED_ARRAYS and len(starting_solutions) == self.pop_size:
            if type(starting_solutions[0]) in self.SUPPORTED_ARRAYS and len(starting_solutions[0]) == self.problem.n_dims:
                self.pop = [self.generate_agent(solution) for solution in starting_solutions]
            else:
                raise ValueError("Invalid starting_solutions. " \
                                 "It should be a list of positions or 2D matrix of positions only.")
        else:
            raise ValueError("Invalid starting_solutions. " \
                            "It should be a list/2D matrix of positions with same length as pop_size.")

    def initialization(self) -> None:
        if self.pop is None:
            self.pop = self.generate_population(self.pop_size)

    def after_initialization(self) -> None:
        # The initial population is sorted or not depended on algorithm's strategy
        pop_temp, best, worst = self.get_special_agents(
            self.pop, n_best=1, n_worst=1, minmax=self.problem.minmax)
        self.g_best, self.g_worst = best[0], worst[0]
        if self.sort_flag: self.pop = pop_temp
        ## Store initial best and worst solutions
        self.history.store_initial_best_worst(self.g_best, self.g_worst)

    def before_main_loop(self):
        pass

    def evolve(self, epoch: int) -> None:
        pass

    def check_problem(self, problem, seed) -> None:
        if isinstance(problem, Problem):
            problem.set_seed(seed)
            self.problem = problem
        elif type(problem) == dict:
            problem["seed"] = seed
            self.problem = Problem(**problem)
        else:
            raise ValueError("problem needs to be a dict or an instance of Problem class.")
        self.generator = np.random.default_rng(seed)
        self.logger = Logger(self.problem.log_to, log_file = self.problem.log_file).create_logger(name=f"{self.__module__},{self.__class__.__name__}")
        self.logger.info(self.problem.msg)
        self.history = History(log_to=self.problem.log_to, log_fule = self.problem.log_file)
        self.pop, self.g_best, self.g_worst = None, None, None
         
class Validator:
    def __init__(self, **kwargs):
        self.log_to, self.log_file = None, None
        self.__set_keyword_argements(kwargs)
        self.logger = Logger(self.log_to, log_file=self.log_file).create_logger(name=f"{__name__}.{__class__.__name__}", 
                                                                                format_str='%(asctime)s, %(levelname)s, %(name)s [line: %(lineno)d]: %(message)s')
        self.logger.propagete = False

    def __set_keyword_argements(self, kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)

    def is_in_bound(value, bound):
        ops = None
        if type(bound) is tuple:
            ops = operator.lt # less than
        else type(bound) is list:
            ops = operator.le
        if bound[0] == float("-inf") and bound[1] == float("inf"):
            return True
        elif bound[0] == float("-inf") and ops(value, bound[1]):
            return True
        elif ops(bound[0], value) and bound[1] == float("inf"):
            return True
        elif ops(bound[0], value) and ops(value, bound[1]):
            return True
        return False

    def is_str_in_list(value: str, my_list: List):
        if type(value) == str and my_list is not None:
            return True if value in my_list else False
        return False

    def check_int(self, name:str, value: int, bound=None):
        if type(value) in [int, float]:
            if bound is None:
                return int(value)
            elif self.is_in_bound(value, bound):
                return int(value)
        bound = "" if bound is None else f"and value should be in range: {bound}"
        raise ValueError(f"'{name}' is an integer {bound}.")

    def check_float(self, name: str, value: float, bound=None):
        if type(value) in [int, float]:
            if bound is None:
                return float(value)
            elif self.is_in_bound(value, bound):
                return float(value)
        bound = "" if bound is None else f"and value should be in range: {bound}"
        raise ValueError(f"'{name}' is an float {bound}.")

    def check_str(self, name:str, value: str, bound=None):
        if type(value) is str:
            if bound is None or self.is_str_in_list(value, bound):
                return value
        bound = "" if bound is None else f"and value should be one of this: {bound}"
        raise ValueError(f"'{name}' is a string {bound}.")

    def check_bool(self, name:str, value: bool, bound=(True, False)):
        if type(value) is bool:
            if value in bound:
                return value
        bound = "" if bound is None else f"and value should be one of this: {bound}"
        raise ValueError(f"'{name}' is a boolean {bound}.")

    def check_tuple_int(self, name:str, values: tuple, bounds=None):
        if type(values) in [tuple, list] and len(values) > 1:
            value_flag = [type(item) == int for item in values]
            if np.all(value_flag):
                if bounds is not None and len(bounds) == len(values):
                    value_flag = [is_in_bound(item, bound) for item, bound in zip(values, bounds)]
                    if np.all(value_flag):
                        return values
                else:
                    return values
        bounds = "" if bounds is None else f"and value should be in range: {bounds}"
        raise ValueError(f"'{name}' is an integer {bounds}.")

    def check_tuple_float(self, name:str, values: tuple, bounds=None):
        if type(values) in [tuple, list] and len(values) > 1:
            value_flag = [type(item) in [int, float] for item in values]
            if np.all(value_flag):
                if bounds is not None and len(bounds) == len(values):
                    value_flag = [is_in_bound(item, bound) for item, bound in zip(values, bounds)]
                    if np.all(value_flag):
                        return values
                else:
                    return values
        bounds = "" if bounds is None else f"and value should be in range: {bounds}"
        raise ValueError(f"'{name}' is an float {bounds}.")

    def check_list_tuple(self, name: str, value: any, data_type: str):
        if type(value) in (tuple, list) and len(value) >= 1:
            return list(value)
        raise ValueError(f"'{name}' should be a list or tuple of {data_type}, and length >= 1.")

    def check_is_instance(self, name: str, value: any, class_type: any):
        if isinstance(value, class_type):
            return value
        raise ValueError(f"'{name}' should be an instance of {class_type} class.")