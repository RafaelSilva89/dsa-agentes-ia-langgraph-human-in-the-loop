# Módulo de compatibilidade (DSA): o pacote `duckduckgo_search` foi descontinuado 
# e renomeado para `ddgs` (https://pypi.org/project/ddgs/). As versões antigas passaram a falhar
# com o erro "202 Ratelimit". Este arquivo redireciona as chamadas antigas (usadas pelo phidata e
# pelo langchain_community) para o `ddgs`, sem precisar alterar o código do projeto.
# Requisito: pip install ddgs (já incluído no requirements.txt).

from ddgs.ddgs import DDGS as _DDGS  # classe real (o pacote expõe um proxy que não pode ser herdado)
from ddgs.exceptions import DDGSException as DuckDuckGoSearchException  # nome antigo da exceção
from ddgs.exceptions import RatelimitException, TimeoutException  

# Backends da biblioteca antiga que não existem mais no ddgs
_BACKENDS = {"api", "html", "lite"}


class DDGS(_DDGS):

    def __init__(self, headers=None, proxy=None, proxies=None, timeout=10, verify=True):
        # `headers` e `proxies` não existem mais no ddgs e são ignorados
        super().__init__(proxy=proxy, timeout=timeout, verify=verify)

    @staticmethod
    def _ajusta(kwargs):
        if kwargs.get("backend") in _BACKENDS:
            kwargs["backend"] = "auto"
        if kwargs.get("region") == "wt-wt":  # região "mundial" da biblioteca antiga; o ddgs não a reconhece
            kwargs.pop("region")
        return kwargs

    @staticmethod
    def _sem_resultados(func, *args, **kwargs):
        # A biblioteca antiga devolvia lista vazia quando não havia resultados; o ddgs lança exceção
        try:
            return func(*args, **kwargs)
        except DuckDuckGoSearchException as e:
            if "No results" in str(e):
                return []
            raise

    # A biblioteca antiga usava o parâmetro `keywords`; o ddgs usa `query`
    def text(self, query=None, keywords=None, **kwargs):
        return self._sem_resultados(super().text, keywords or query, **self._ajusta(kwargs))

    def news(self, query=None, keywords=None, **kwargs):
        return self._sem_resultados(super().news, keywords or query, **self._ajusta(kwargs))

    def images(self, query=None, keywords=None, **kwargs):
        return self._sem_resultados(super().images, keywords or query, **self._ajusta(kwargs))
