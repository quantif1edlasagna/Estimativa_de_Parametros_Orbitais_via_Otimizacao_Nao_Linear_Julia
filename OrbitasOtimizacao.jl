### A Pluto.jl notebook ###
# v0.20.5

using Markdown
using InteractiveUtils

# ╔═╡ 03c6ee09-e69d-4d95-ad1b-c5f219b65a75
using LinearAlgebra

# ╔═╡ baca2760-c671-11f0-2b51-cb43a12ec06b
#Paramêtros Orbitais via Otimização


# ╔═╡ b73e57ad-364c-4717-aa69-f43160d9db35
#Método do Gradiente
#1 Resolução da Equação de Kepler
#2 Cálcular a Posição Orbital
#3 Encontrar a função Objetivo
#4 Cálculo do Gradiente
#5 Método do Gradiente

# ╔═╡ 85ddde3e-56e7-4255-9f11-e2549d9e2d1d
function resoluçãoKepler(M, e; tol=1e-12, max_iter=50)
    E = M  # Chute inicial
    for i in 1:max_iter
        f = E - e * sin(E) - M      # f(E) = E - e*sin(E) - M
        f_primo = 1 - e * cos(E)    # f'(E) = 1 - e*cos(E)
        ΔE = -f / f_primo           # Newton: ΔE = -f(E)/f'(E)
        E += ΔE
        if abs(ΔE) < tol
            break
        end
    end
    return E
end

# ╔═╡ 624da95c-1e3d-45be-8fab-da19237c6eb4
const μ = 398600.4418

# ╔═╡ d77fa446-edca-4593-9e15-2e19379f1303
function posiçãoOrbital(t, θ)
    # Extrai parâmetros
    a, e, i, Ω, ω, τ = θ
    
    # Movimento orbital
    n = sqrt(μ / a^3)      # Movimento médio
    M = n * (t - τ)        # Anomalia média

	E = resoluçãoKepler(M, e)
	
    # Coordenadas no plano orbital
    x = a * (cos(E) - e)
    y = a * sqrt(1 - e^2) * sin(E)
    z = 0.0
    
    # Transformação para sistema inercial
    cos_Ω = cos(Ω)
    sin_Ω = sin(Ω)
    cos_ω = cos(ω)
    sin_ω = sin(ω)
    cos_i = cos(i)
    sin_i = sin(i)
    
    X = (cos_Ω * cos_ω - sin_Ω * sin_ω * cos_i) * x + (-cos_Ω * sin_ω - sin_Ω * cos_ω * cos_i) * y
    Y = (sin_Ω * cos_ω + cos_Ω * sin_ω * cos_i) * x + (-sin_Ω * sin_ω + cos_Ω * cos_ω * cos_i) * y
    Z = (sin_ω * sin_i) * x + (cos_ω * sin_i) * y
    
    return [X, Y, Z]
end

# ╔═╡ 57f67de1-70dd-41f3-89ea-f3969738d057
function funçãoObjetivo(θ, t_obs, r_obs)
    total_error = 0.0
    for k in 1:length(t_obs)
        r_pred = posiçãoOrbital(t_obs[k], θ)
        residual = r_obs[k] - r_pred
        total_error += dot(residual, residual)  
    end
    return total_error
end

# ╔═╡ 81408ef3-b40e-4748-b1a9-5ceaeff398dd
function calcularGradiente(θ, t_obs, r_obs; h=1e-8)
    grad = zeros(length(θ))
    J0 = funçãoObjetivo(θ, t_obs, r_obs)
    
    for i in 1:length(θ)
        θ_perturbed = copy(θ)
        θ_perturbed[i] += h              # Perturba i-ésimo parâmetro
        
        J_perturbed = funçãoObjetivo(θ_perturbed, t_obs, r_obs)
        grad[i] = (J_perturbed - J0) / h # ∂J/∂θ_i ≈ [J(θ+h) - J(θ)]/h
    end
    return grad
end

# ╔═╡ 5f97ba13-2f25-46a3-bfcc-0d35b827dea1
function project_to_feasible(θ)
    a, e, i, Ω, ω, τ = θ
    
    # Aplicar restrições
    a_proj = max(a, 1e-6)                    # a > 0
    e_proj = clamp(e, 1e-6, 1 - 1e-6)       # 0 < e < 1
    i_proj = clamp(i, 0, π)                  # i ∈ [0, π]
    Ω_proj = mod(Ω, 2π)                      # Ω ∈ [0, 2π)
    ω_proj = mod(ω, 2π)                      # ω ∈ [0, 2π)
    τ_proj = τ                               # τ ∈ ℝ
    
    return [a_proj, e_proj, i_proj, Ω_proj, ω_proj, τ_proj]
end

# ╔═╡ e98ec597-9ba9-4226-9b82-881a2c4ca898
function métodoGradiente(θ_init, t_obs, r_obs; α=1e-15, max_iter=1000, tol=1e-6)
    θ = copy(θ_init)
    
    for iter in 1:max_iter
        # 1. Avaliar função e gradiente
        J = funçãoObjetivo(θ, t_obs, r_obs)
        grad = calcularGradiente(θ, t_obs, r_obs)
        
        # 2. Critério de parada
        if norm(grad) < tol
            break
        end
        
        # 3. Atualização: θ_{k+1} = θ_k - α * ∇J(θ_k)
        θ_new = θ - α * grad
        
        # 4. Projeção nas restrições
        θ_new = project_to_feasible(θ_new)
        
        θ = θ_new
    end
    return θ
end

# ╔═╡ 893dacfa-cc39-4dd5-87e3-3945e66f793a
# Teste 1: Órbita circular (excentricidade zero)
begin
println("=== Teste 1: Órbita Circular ===")

# Parâmetros iniciais para órbita circular
θ_init_circular = [7000.0, 0.01, π/6, π/4, π/3, 0.0]  # a, e, i, Ω, ω, τ

# Gerar dados observados sintéticos (órbita circular)
t_obs_circular = range(0, stop=2*3600, length=50)  # 2 horas de observação
r_obs_circular = [posiçãoOrbital(t, θ_init_circular) for t in t_obs_circular]

# Executar otimização
θ_opt_circular = métodoGradiente(
    θ_init_circular, 
    t_obs_circular, 
    r_obs_circular,
    α=1e-12,
    max_iter=500
)

println("Parâmetros iniciais: ", θ_init_circular)
println("Parâmetros otimizados: ", θ_opt_circular)
println("Função objetivo inicial: ", funçãoObjetivo(θ_init_circular, t_obs_circular, r_obs_circular))
println("Função objetivo final: ", funçãoObjetivo(θ_opt_circular, t_obs_circular, r_obs_circular))
end

# ╔═╡ c6c9d696-8b11-4977-868b-5b990f230f04
begin
# Teste 3: Caso com ruído nos dados observados
println("\n=== Teste 3: Dados com Ruído ===")

using Random
Random.seed!(123)  # Para reproducibilidade

# Adicionar ruído aos dados observados
ruído = 0.3  # km de ruído
r_obs_ruidoso = [r + ruído * randn(3) for r in r_obs_circular]

# Executar otimização com dados ruidosos
θ_opt_ruidoso = métodoGradiente(
    θ_init_circular, 
    t_obs_circular, 
    r_obs_ruidoso,
    α=1e-13,
    max_iter=600
)

println("Parâmetros iniciais: ", θ_init_circular)
println("Parâmetros otimizados: ", θ_opt_ruidoso)
println("Função objetivo inicial: ", funçãoObjetivo(θ_init_circular, t_obs_circular, r_obs_ruidoso))
println("Função objetivo final: ", funçãoObjetivo(θ_opt_ruidoso, t_obs_circular, r_obs_ruidoso))
end

# ╔═╡ 58facab8-90f4-43b0-bf0f-45e7b9e33e6f
# Teste 2: Órbita elíptica com maior excentricidade
begin
println("\n=== Teste 2: Órbita Elíptica ===")

# Parâmetros iniciais para órbita elíptica
θ_init_eliptica = [10000.0, 0.3, π/4, π/3, π/2, 100.0]

# Gerar dados observados sintéticos (órbita elíptica)
t_obs_eliptica = range(0, stop=4*3600, length=80)  # 4 horas de observação
r_obs_eliptica = [posiçãoOrbital(t, θ_init_eliptica) for t in t_obs_eliptica]

# Executar otimização
θ_opt_eliptica = métodoGradiente(
    θ_init_eliptica, 
    t_obs_eliptica, 
    r_obs_eliptica,
    α=1e-13,
    max_iter=800
)

println("Parâmetros iniciais: ", θ_init_eliptica)
println("Parâmetros otimizados: ", θ_opt_eliptica)
println("Função objetivo inicial: ", funçãoObjetivo(θ_init_eliptica, t_obs_eliptica, r_obs_eliptica))
println("Função objetivo final: ", funçãoObjetivo(θ_opt_eliptica, t_obs_eliptica, r_obs_eliptica))
end

# ╔═╡ 00000000-0000-0000-0000-000000000001
PLUTO_PROJECT_TOML_CONTENTS = """
[deps]
LinearAlgebra = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"
Random = "9a3f8284-a2c9-5f02-9a11-845980a1fd5c"
"""

# ╔═╡ 00000000-0000-0000-0000-000000000002
PLUTO_MANIFEST_TOML_CONTENTS = """
# This file is machine-generated - editing it directly is not advised

julia_version = "1.11.4"
manifest_format = "2.0"
project_hash = "f479011a250b0799ce99df8978eea5d0a8ab069c"

[[deps.Artifacts]]
uuid = "56f22d72-fd6d-98f1-02f0-08ddc0907c33"
version = "1.11.0"

[[deps.CompilerSupportLibraries_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "e66e0078-7015-5450-92f7-15fbd957f2ae"
version = "1.1.1+0"

[[deps.Libdl]]
uuid = "8f399da3-3557-5675-b5ff-fb832c97cbdb"
version = "1.11.0"

[[deps.LinearAlgebra]]
deps = ["Libdl", "OpenBLAS_jll", "libblastrampoline_jll"]
uuid = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"
version = "1.11.0"

[[deps.OpenBLAS_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "Libdl"]
uuid = "4536629a-c528-5b80-bd46-f80d51c5b363"
version = "0.3.27+1"

[[deps.Random]]
deps = ["SHA"]
uuid = "9a3f8284-a2c9-5f02-9a11-845980a1fd5c"
version = "1.11.0"

[[deps.SHA]]
uuid = "ea8e919c-243c-51af-8825-aaa63cd721ce"
version = "0.7.0"

[[deps.libblastrampoline_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "8e850b90-86db-534c-a0d3-1478176c7d93"
version = "5.11.0+0"
"""

# ╔═╡ Cell order:
# ╠═baca2760-c671-11f0-2b51-cb43a12ec06b
# ╠═b73e57ad-364c-4717-aa69-f43160d9db35
# ╠═03c6ee09-e69d-4d95-ad1b-c5f219b65a75
# ╠═85ddde3e-56e7-4255-9f11-e2549d9e2d1d
# ╠═d77fa446-edca-4593-9e15-2e19379f1303
# ╠═57f67de1-70dd-41f3-89ea-f3969738d057
# ╠═81408ef3-b40e-4748-b1a9-5ceaeff398dd
# ╠═e98ec597-9ba9-4226-9b82-881a2c4ca898
# ╠═624da95c-1e3d-45be-8fab-da19237c6eb4
# ╠═5f97ba13-2f25-46a3-bfcc-0d35b827dea1
# ╠═893dacfa-cc39-4dd5-87e3-3945e66f793a
# ╠═58facab8-90f4-43b0-bf0f-45e7b9e33e6f
# ╠═c6c9d696-8b11-4977-868b-5b990f230f04
# ╟─00000000-0000-0000-0000-000000000001
# ╟─00000000-0000-0000-0000-000000000002
