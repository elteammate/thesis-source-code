from .simple_linear_regression import SimpleLinearRegression
from .ill_linear_regression import IllConditionedLinearRegression
from .xor import XorProblem
from .mnist import MnistProblem
from .cifar import CifarProblem
from .lm import LanguageModelProblem

problems = [
    SimpleLinearRegression(2),
    SimpleLinearRegression(16),
    SimpleLinearRegression(1024),
    IllConditionedLinearRegression(2),
    IllConditionedLinearRegression(16),
    IllConditionedLinearRegression(1024),
    XorProblem(2),
    XorProblem(8),
    MnistProblem(),
    CifarProblem(),
    LanguageModelProblem(),
]
