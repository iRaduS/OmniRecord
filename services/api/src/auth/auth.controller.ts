import { Controller, Get, HttpCode, Inject, Post, Req, Res } from '@nestjs/common';
import { ApiTags } from '@nestjs/swagger';
import {
  AuthOptionsSchema,
  AuthTokenSchema,
  LoginBodySchema,
  MeSchema,
  SignupBodySchema,
  type LoginBody,
  type SignupBody,
} from '@omnirecord/contracts';
import type { FastifyReply, FastifyRequest } from 'fastify';
import { API_ENV, type ApiEnv } from '../config/env';
import { parseCookies, serializeCookie } from '../common/cookies';
import { hashIp, sha256Hex } from '../common/crypto';
import { forbidden } from '../common/errors';
import { RATE_RULES, RateLimitService } from '../common/rate-limit';
import { ApiZodBody, ApiZodResponse, ZBody } from '../common/zod';
import { AuthService, type ClientMeta, type IssuedTokens } from './auth.service';
import { CurrentUser, Staff } from './guards';
import { REFRESH_COOKIE, REFRESH_COOKIE_PATH, REFRESH_TTL_S, originAllowed } from './tokens';

@ApiTags('auth')
@Controller()
export class AuthController {
  constructor(
    private readonly auth: AuthService,
    private readonly limits: RateLimitService,
    @Inject(API_ENV) private readonly env: ApiEnv,
  ) {}

  @Post('auth/signup')
  @ApiZodBody(SignupBodySchema)
  @ApiZodResponse(AuthTokenSchema, 201)
  async signup(
    @ZBody(SignupBodySchema) body: SignupBody,
    @Req() req: FastifyRequest,
    @Res({ passthrough: true }) reply: FastifyReply,
  ) {
    const meta = this.meta(req);
    this.limits.consume(`signup:ip:${meta.ipHash}`, RATE_RULES.signupPerIp);
    return this.respond(reply, await this.auth.signup(body, meta));
  }

  @Post('auth/login')
  @HttpCode(200)
  @ApiZodBody(LoginBodySchema)
  @ApiZodResponse(AuthTokenSchema)
  async login(
    @ZBody(LoginBodySchema) body: LoginBody,
    @Req() req: FastifyRequest,
    @Res({ passthrough: true }) reply: FastifyReply,
  ) {
    const meta = this.meta(req);
    this.limits.consume(`login:ip:${meta.ipHash}`, RATE_RULES.loginPerIp);
    this.limits.consume(`login:account:${sha256Hex(body.email)}`, RATE_RULES.loginPerAccount);
    return this.respond(reply, await this.auth.login(body, meta));
  }

  /** Rotates the refresh cookie. Only from an app origin: the cookie alone is not enough. */
  @Post('auth/refresh')
  @HttpCode(200)
  @ApiZodResponse(AuthTokenSchema)
  async refresh(@Req() req: FastifyRequest, @Res({ passthrough: true }) reply: FastifyReply) {
    this.checkOrigin(req);
    const meta = this.meta(req);
    this.limits.consume(`refresh:ip:${meta.ipHash}`, RATE_RULES.refreshPerIp);
    try {
      return this.respond(reply, await this.auth.refresh(this.cookie(req), meta));
    } catch (e) {
      this.clearCookie(reply);
      throw e;
    }
  }

  @Post('auth/logout')
  @HttpCode(204)
  async logout(@Req() req: FastifyRequest, @Res({ passthrough: true }) reply: FastifyReply) {
    this.checkOrigin(req);
    await this.auth.logout(this.cookie(req));
    this.clearCookie(reply);
  }

  /** Public: whether the dashboard should offer open sign-up. Invite links work either way. */
  @Get('auth/options')
  @ApiZodResponse(AuthOptionsSchema)
  options() {
    return { signupOpen: this.env.ALLOW_SIGNUP };
  }

  @Get('me')
  @Staff()
  @ApiZodResponse(MeSchema)
  me(@CurrentUser() user: { id: string }) {
    return this.auth.me(user.id);
  }

  private meta(req: FastifyRequest): ClientMeta {
    const ua = req.headers['user-agent'];
    return {
      userAgent: typeof ua === 'string' ? ua : null,
      ipHash: hashIp(this.env.IP_HASH_SALT, req.ip),
    };
  }

  private cookie(req: FastifyRequest): string | undefined {
    return parseCookies(req.headers.cookie)[REFRESH_COOKIE];
  }

  private checkOrigin(req: FastifyRequest): void {
    const origin = req.headers.origin;
    if (!originAllowed(typeof origin === 'string' ? origin : undefined, this.env.APP_ORIGINS))
      throw forbidden('This request must come from the OmniRecord dashboard.');
  }

  private respond(reply: FastifyReply, tokens: IssuedTokens) {
    reply.header(
      'set-cookie',
      serializeCookie(REFRESH_COOKIE, tokens.refreshToken, {
        maxAgeS: REFRESH_TTL_S,
        path: REFRESH_COOKIE_PATH,
        httpOnly: true,
        secure: this.env.NODE_ENV === 'production',
        sameSite: 'Strict',
      }),
    );
    reply.header('cache-control', 'no-store');
    return { accessToken: tokens.accessToken };
  }

  private clearCookie(reply: FastifyReply) {
    reply.header(
      'set-cookie',
      serializeCookie(REFRESH_COOKIE, '', {
        maxAgeS: 0,
        path: REFRESH_COOKIE_PATH,
        httpOnly: true,
        secure: this.env.NODE_ENV === 'production',
        sameSite: 'Strict',
      }),
    );
  }
}
